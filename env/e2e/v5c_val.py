"""Validate every V5-C EMA with the V5-B official scoring and candidate table format."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import distributed as dist

from env.e2e.v5b_val import (OUTPUTS, merge_shards, oracle_epochs, pack_candidates,
                             save_checkpoint, score, validation_copy)
from env.e2e.v5c_common import (WORK, audit, cache_binding, check_outputs, config, move, read, save,
                                 setup, sha, source_hashes, tested_sources, verify_device_nodes, verify_proofs)


def update_curve(curve, record):
    value = record['val_score']
    if (not math.isfinite(value) or not 0 <= value <= 1 or record['epoch'] != len(curve)+1
            or record['step'] != 2660*record['epoch']):
        raise ValueError('Invalid validation result or epoch boundary')
    improved = not curve or value > max(r['val_score'] for r in curve)
    curve.append(record)
    return improved


def restore_curve(out, state):
    curve = []
    for row in state['curve']:
        update_curve(curve, row)
    if state['epoch'] != len(curve) or sha(out/'best.ckpt') != state['best_sha256']:
        raise ValueError('Inconsistent best/last or curve')
    save(out/'curve.json', curve)


def val_batch(cfg):
    report = read(WORK/'val_probe.json')
    batch = cfg['val_batch']
    if (batch != report['batch'] or batch not in (32, 64) or report['sources'] != tested_sources(source_hashes())
            or not verify_proofs(report['devices'])
            or any(d['frames'] != batch or any(d[trial][k] != 0. for k in OUTPUTS)
                   for d in report['devices'] for trial in ('warm', 'active'))):
        raise ValueError('Unverified validation batch')
    return batch


@torch.no_grad()
def compare_batch(ema, batch, result):
    errors = dict.fromkeys(OUTPUTS, 0.)
    for start in range(0, len(result['poses']), 8):
        ref = ema(**{k: v[start:start+8] for k, v in batch.items()})
        for k in OUTPUTS:
            actual = result[k][start:start+8]
            if not torch.equal(actual, ref[k]):
                raise ValueError(f'Batch-8 drift in {k}: {(actual-ref[k]).abs().max().item()}')
    return errors


@torch.no_grad()
def batch_probe(path):
    """Compare the wide forward on real inputs to unmodified eight-frame forwards."""
    from env.e2e.v5c_train import PackedDataset, build
    from torch.utils.data import DataLoader

    cfg = config(path)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('gloo')
    if not rank:
        cache_binding(cfg)
    dist.barrier()
    ckpt = Path(read(cfg['v4_config'])['work_dir'])/'train/epoch_8.pth'
    model = build(cfg, ckpt).eval().to(device)
    audit(model)
    size = cfg['val_batch']
    loader = DataLoader(PackedDataset(cfg, 'val'), batch_size=size, sampler=range(rank, 4*size, 4),
                        num_workers=cfg['val_workers'], persistent_workers=True, pin_memory=True)
    x, ids = next(iter(loader))
    batch = move(x, device)
    rng = torch.Generator().manual_seed(2026)
    for trial in ('warm', 'active'):
        if trial == 'active':
            for layer in [l.control for l in model.layers]+[model.sampler.geo_proj[-1],
                                                          model.sampler.geo_proj_ground[-1]]:
                for param in layer.parameters():
                    param.copy_(torch.randn(param.shape, generator=rng)*.012)
        scheduled = validation_copy(model)
        torch.cuda.synchronize(device)
        start = time.monotonic()
        result = scheduled(**batch)
        torch.cuda.synchronize(device)
        proof[trial+'_seconds'] = time.monotonic()-start
        if not check_outputs(result):
            raise FloatingPointError('Invalid batch output')
        proof[trial] = compare_batch(model, batch, result)
    proof.update(frames=len(ids), peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
    peers = [None]*4
    dist.all_gather_object(peers, proof)
    if not verify_proofs(peers):
        raise RuntimeError('Invalid batch-probe hardware or peak memory')
    if not rank:
        save(WORK/'val_probe.json', dict(sources=source_hashes(path), batch=size, devices=peers))
        print('Verified validation batch', val_batch(cfg), peers, flush=True)
    dist.destroy_process_group()


def validate(net, ema, opt, loader, device, cfg, out, epoch, step, writer):
    path = out/'val'/f'epoch_{epoch}'
    path.mkdir(exist_ok=True, parents=True)
    rank = device.index
    parts = []
    with torch.no_grad():
        ema.eval()
        scheduled = validation_copy(ema) if loader.batch_size > 8 else ema
        for x, batch_ids in loader:
            batch = move(x, device)
            result = scheduled(**batch)
            if not parts:
                compare_batch(ema, batch, result)
            if not check_outputs(result) or torch.cuda.max_memory_allocated() >= cfg['peak_gib']*2**30:
                raise RuntimeError('Validation numerical or memory failure')
            parts.append(dict(index=batch_ids.numpy(), **pack_candidates(result)))
        del scheduled
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tokens = [loader.dataset.records[i]['token'] for i in data['index']]
    shard = path/f'rank_{rank}.npz'
    np.savez_compressed(shard, tokens=tokens, **data)
    save(shard.with_suffix('.json'), dict(sha256=sha(shard), nodes=verify_device_nodes()))
    dist.barrier()
    if rank == 0:
        save(path/'config.json', cfg)
        subprocess.run([sys.executable, '-B', '-m', 'env.e2e.v5c_val', 'score', '--path', str(path)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'), check=True)
        curve_path = out/'curve.json'
        curve = read(curve_path) if curve_path.exists() else []
        record = dict(epoch=epoch, step=step, **read(path/'metrics.json'))
        improved = update_curve(curve, record)
        best = out/'best.ckpt'
        state = dict(ema=ema.state_dict(), raw=net.state_dict(), epoch=epoch, step=step, config=cfg,
                     val_score=record['val_score'], release=read(out/'release.json'))
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(out/'last.ckpt', dict(**state, optimizer=opt.state_dict(),
                                             curve=curve, best_sha256=sha(best)))
        save(curve_path, curve)
        for key, value in record['metrics'].items():
            writer.add_scalar('val/'+key, value, step)
        writer.flush()
        print(json.dumps(curve[-1]), flush=True)
        if epoch == cfg['epochs']:
            save(out/'completed.json', dict(reason='epoch_limit',
                 validation_sha256=sha(__file__), best_checkpoint=str(best.resolve()), sha256=sha(best),
                 best=max(curve, key=lambda e: e['val_score']), curve=curve, last_sha256=sha(out/'last.ckpt')))
    dist.barrier()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['score', 'oracle', 'batch_probe'])
    parser.add_argument('--path', required=True, type=Path)
    args = parser.parse_args()
    if args.stage == 'batch_probe':
        batch_probe(args.path)
        sys.exit(0)
    if not __debug__ or os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise RuntimeError('CPU scoring with checks enabled is required')
    if args.stage == 'score':
        score(read(args.path/'config.json'), args.path)
    else:
        oracle_epochs(config(args.path), None)
