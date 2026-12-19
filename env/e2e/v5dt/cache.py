"""Only publish missing real historical frames. Stages are disjoint, restartable shards."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from env.e2e import build_v5d_cache as teacher
from env.e2e.listwise_cache import immutable_json
from env.navsim.data import NavtrainDataset
from .common import CACHE, SPLITS, WORK, base, config, gate_indices, read, save, sha
from .data import file_path, load
from .device import setup, verify_proofs
from .windows import old_rows

STAGES = ('diagnostic', 'gate', 'full')


def identity(cfg):
    # Preload the 5090 timm build before the legacy teacher adjusts sys.path.
    import timm
    actual = teacher.cache_identity(cfg)
    old = read(base.CACHE/'identity.json')
    if actual != dict(old, torch=actual['torch'], opencv=actual['opencv']):
        raise ValueError('Frozen model, calibration, split or schema mismatch')
    audit = read(WORK/'windows.json')
    if (audit['old'] != sha(base.CACHE/'identity.json') or audit['diagnostic'] != sha(WORK/'diagnostic.json')
            or audit['source'] != sha(Path(__file__).with_name('windows.py'))):
        raise ValueError('Stale source join')
    for split, checks in audit['splits'].items():
        if checks['index'] != sha(WORK/f'{split}.json') or checks['original'] != sha(base.CACHE/f'full_{split}.json'):
            raise ValueError(split)
    return dict(teacher=actual, windows=sha(WORK/'windows.json'), old=old, builder=sha(__file__))


def jobs(stage):
    result = []
    previous = {r['token'] for name in STAGES[:STAGES.index(stage)] for r in read(CACHE/f'{name}.json')['records']}
    for split in (SPLITS if stage == 'full' else ['train']):
        known = {r['token'] for r in old_rows(split)} | previous
        rows = read(WORK/f'{split}.json')
        ids = ([r['index'] for r in read(WORK/'diagnostic.json')] if stage == 'diagnostic'
               else gate_indices() if stage == 'gate' else range(len(rows)))
        for i in ids:
            for h, t in enumerate(rows[i]['keys'][:3]):
                if t not in known:
                    result.append(dict(split=split, token=t, index=i, current=rows[i]['token'], h=h, new=True))
                    known.add(t)
    return result


def publish(row, data):
    path = file_path(row['split'], row)
    teacher.validate(data)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    with temp.open('wb') as f:
        np.savez(f, **data)
    temp.replace(path)
    return dict(row, sha256=sha(path), bytes=path.stat().st_size)


def worker(stage, items, rank, n, cfg, device, proof):
    datasets = {s: NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], s) for s in SPLITS}
    def frames(rows):
        for r in rows:
            current, window, _ = datasets[r['split']].record(r['index'])
            if current != r['current']:
                raise ValueError(r)
            yield window[r['h']]

    import timm
    net = teacher.FrozenDualTeacherExtractor(cfg['teachers'], device)
    blobs = datasets['train'].blobs
    log = CACHE/f'{stage}_{rank}.jsonl'
    existing = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    for row, job in zip(existing, items[:len(existing)], strict=True):
        if any(row[k] != v for k, v in job.items()) or row['sha256'] != sha(file_path(row['split'], row)):
            raise ValueError(f'Bad previous frame {row}')
    todo = items[len(existing):]
    start = time.monotonic()
    with log.open('a', buffering=1) as out, ThreadPoolExecutor(2) as pool:
        pending = []
        def commit():
            row = pending.pop(0).result()
            existing.append(row)
            out.write(json.dumps(row)+'\n')
            if len(existing) == 1 or len(existing) % 100 == 0 or len(existing) == len(items):
                print(stage, rank, len(existing), len(items), round(time.monotonic()-start, 2))
        for r, data in zip(todo, teacher.extract_frames(net, blobs, frames(todo)), strict=True):
            pending.append(pool.submit(publish, r, data))
            if len(pending) >= 4:
                commit()
        while pending:
            commit()
    replay = existing[:8] if stage != 'full' else []
    for r, data in zip(replay, teacher.extract_frames(net, blobs, frames(replay)), strict=True):
        stored, _ = load(r['split'], r)
        if any(stored[k].tobytes() != v.tobytes() for k, v in data.items()):
            raise ValueError(f'Teacher replay failed {r}')
    black = {}
    if stage == 'gate':
        for i in gate_indices()[-32:][rank::n]:
            _, history, _ = datasets['train'].record(i)
            rigs = []
            for f in history:
                rgb, k, ext = teacher.old.images(blobs, f)
                rigs.append(([np.zeros_like(x) for x in rgb], k, ext))
            for j, data in enumerate(net(rigs)):
                path = CACHE/f'black_{i}_{j}.npz'
                np.savez(path, **data)
                black[str(path)] = sha(path)
    proof.update(count=len(items), replay=len(replay), black=black, peak_gib=torch.cuda.max_memory_reserved()/2**30)
    return proof


def main(stage):
    cfg = config()
    device, proof = setup(teacher=True)
    dist.init_process_group('gloo', timeout=timedelta(hours=10))
    rank, n = dist.get_rank(), dist.get_world_size()
    if not rank:
        CACHE.mkdir(exist_ok=True)
        immutable_json(CACHE/'identity.json', identity(cfg))
        tasks = jobs(stage)
        if shutil.disk_usage(CACHE).free < len(tasks)*21*2**20:
            raise OSError('Insufficient cache space')
        immutable_json(CACHE/f'{stage}_plan.json', dict(tasks=tasks, workers=n, binding=sha(CACHE/'identity.json')))
        print(stage, len(tasks), 'new frames')
    dist.barrier()
    plan = read(CACHE/f'{stage}_plan.json')
    proof = worker(stage, plan['tasks'][rank::n], rank, n, cfg, device, proof)
    proofs = [None]*n
    dist.all_gather_object(proofs, proof)
    if not rank:
        rows = []
        if not verify_proofs(proofs, teacher=True):
            raise RuntimeError('Teacher GPU proof')
        for i, p in enumerate(proofs):
            part = [json.loads(r) for r in (CACHE/f'{stage}_{i}.jsonl').read_text().splitlines()]
            if p['count'] != len(part) or (stage != 'full' and p['replay'] != min(8, len(part))):
                raise ValueError(p)
            for r, job in zip(part, tasks[i::n], strict=True):
                if any(r[k] != v for k, v in job.items()):
                    raise ValueError(job)
            rows.extend(part)
        save(CACHE/f'{stage}.json', dict(records=rows, devices=proofs, binding=plan['binding'],
                                          plan=sha(CACHE/f'{stage}_plan.json')))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main(sys.argv[1])
