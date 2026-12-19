"""Stage evidence, independent of any earlier model's pass/fail decision."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from env.e2e import v5d_coverage as coverage
from env.e2e.v4_gate import trend
from env.e2e.v5b_train import KEYS
from .cache import STAGES, identity, jobs
from .common import CACHE, SPLITS, WORK, base, config, gate_indices, read, save, sha, sources
from .data import file_path
from .device import verify_proofs
from .windows import old_rows


def success(name):
    if (WORK/f'{name}.exit').read_text().strip() != '0':
        raise ValueError(f'{name} failed')


def require_units():
    success('units')
    proof = read(WORK/'units.json')
    if not proof['passed'] or len(set(proof['tests'])) != 16 or proof['sources'] != sources():
        raise ValueError('Incomplete or stale CPU tests')


def check_cache(stage):
    success(stage+'_cache')
    info = read(CACHE/f'{stage}.json')
    plan = CACHE/f'{stage}_plan.json'
    if (info['binding'] != sha(CACHE/'identity.json') or info['plan'] != sha(plan)
            or not verify_proofs(info['devices'], teacher=True)):
        raise ValueError(stage)
    expected = jobs(stage)
    if read(plan)['tasks'] != expected or len(expected) != len(info['records']):
        raise ValueError('Missing or unexpected frame')
    found = {r['token']: r for r in info['records']}
    for job in expected:
        row = found[job['token']]
        if any(row[k] != v for k, v in job.items()):
            raise ValueError(row)
    if stage != 'full' and sum(p['replay'] for p in info['devices']) < min(len(expected),64):
        raise ValueError('Incomplete replay')
    if stage == 'gate':
        black = {k:v for p in info['devices'] for k,v in p['black'].items()}
        if len(black) != 128 or any(sha(k) != v for k,v in black.items()):
            raise ValueError('Incomplete four-frame black RGB probe')


def coverage_audit():
    require_units()
    for name in STAGES[:2]:
        check_cache(name)
    base.planner_type()
    torch.set_num_threads(1)
    table = old_rows('train')
    rows = [table[i] for i in gate_indices()]
    with ProcessPoolExecutor(max_workers=16) as pool:
        occ, pitch, far, distance = map(np.asarray, zip(*pool.map(coverage.one, rows, chunksize=4)))
    bins = np.digitize(pitch, np.unique(np.percentile(pitch, [25,50,75])))
    groups = [coverage.summarize(*(v[bins == i] for v in (occ,far,distance,pitch))) for i in np.unique(bins)]
    if not (all(min(g['far_slots_mean']) > 0 for g in groups)
            and occ.any((0,1,2)).all() and occ.any((1,2,3)).all()):
        raise ValueError('Insufficient surface coverage')
    save(WORK/'coverage.json', dict(summary=coverage.summarize(occ,far,distance,pitch), pitch_groups=groups,
                                    source=sha(CACHE/'gate.json'), passed=True))


def verify_full():
    for split in SPLITS:
        records = old_rows(split)+[r for name in STAGES for r in read(CACHE/f'{name}.json')['records']
                                   if r['split'] == split]
        keys = {k for r in read(WORK/f'{split}.json') for k in r['keys']}
        if len(records) != len(keys) or keys != {r['token'] for r in records}:
            raise ValueError(f'Incomplete {split}')
        def check(row):
            path = file_path(split, row)
            if path.is_symlink() or path.stat().st_size != row['bytes']:
                raise ValueError(str(path))
        with ThreadPoolExecutor(24) as pool:
            for _ in pool.map(check, records):
                pass
        print('Checked lengths, SHA256 verified on read', split, len(records))


def release(full=False):
    cfg = config()
    require_units()
    v4 = read(cfg['v4_config'])
    audit = read(WORK/'coverage.json')
    diag = read(WORK/'geometry.json')
    if (not audit['passed'] or audit['source'] != sha(CACHE/'gate.json') or audit['summary']['n'] != 3200
            or read(CACHE/'identity.json') != identity(cfg) or diag['cache'] != sha(CACHE/'diagnostic.json')
            or diag['tokens'] != sha(WORK/'diagnostic.json') or len(diag['groups']) != 120
            or diag['source'] != sha(Path(__file__).with_name('geometry.py'))):
        raise ValueError('Coverage / input / geometry drift')
    files = [WORK/'units.json', WORK/'coverage.json', WORK/'windows.json', WORK/'geometry.json', CACHE/'identity.json',
             Path(cfg['control_anchors']), Path(v4['cache'])/'release.json', Path(v4['cache'])/'sample_weight.npy',
             Path(v4['road_cache'])/'manifest.json', Path(v4['metric_index'])]
    for stage in (STAGES if full else STAGES[:2]):
        check_cache(stage)
        files.append(CACHE/f'{stage}.json')
    if full:
        files += [WORK/'gate/summary.json', WORK/'gate/iterations.jsonl']
    return {**sources(), **{str(p):sha(p) for p in files}}


def decision(rows, peers):
    if [r['step'] for r in rows] != list(range(1, 101)):
        raise ValueError('Expected exactly 100 updates')
    trends = {k: trend(np.array([r['raw/'+k] for r in rows])) for k in KEYS}
    total = trend(np.array([r['total'] for r in rows]))
    seen = [i for p in peers for i in p['indices']]
    checks = dict(devices=verify_proofs(peers),
                  finite=all(r['finite'] and all(math.isfinite(x) for x in r.values()) for r in rows),
                  scratch=len({p['initial_sha256'] for p in peers}) == 1,
                  memory=all(p['reserved_gib'] < 85. for p in peers),
                  unique=len(seen) == len(set(seen)) == 3200
                         and all(p['indices'] == gate_indices()[i::8] for i, p in enumerate(peers)),
                  deterministic=all(p['sampling']['repeat'] for p in peers),
                  convergence=total['last20'] < total['first20'] and not total['sustained_divergence'],
                  gradients=all(p['gradients_passed'] and min(p['gradient_peaks'].values()) > 0 for p in peers),
                  history=all(max(r[k] for r in rows) > 0 for k in ('weight','local_mean','road_norm','global_norm'))
                          and all(p['blind']['history_logit'] > 0 for p in peers))
    for kind in ('black', 'zero_depth'):
        checks[kind] = all(p['blind'][kind+'_max_m'] > .1 for p in peers)
    return dict(checks=checks, passed=all(checks.values()), steps=len(rows), devices=peers,
                trends=trends, total=total, unique_frames=len(set(seen)))


def require_gate():
    success('gate')
    success('smoke')
    path = WORK/'gate'
    summary = read(path/'summary.json')
    rows = [json.loads(line) for line in (path/'iterations.jsonl').read_text().splitlines()]
    result = decision(rows, [read(path/f'rank_{i}.json') for i in range(8)])
    if (not result['passed'] or any(summary[k] != v for k,v in result.items())
            or summary['release'] != read(path/'release.json') or summary['release'] != release()
            or summary['log_sha256'] != sha(path/'iterations.jsonl')):
        raise RuntimeError('Incomplete or stale gate')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'full':
        require_gate()
        release(True)
        verify_full()
    else:
        dict(units=require_units, coverage=coverage_audit, gate=require_gate)[mode]()
