"""CPU-only V4-B Ep7 remapping. Run val before test in the v1.1 environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import digest, immutable_json, read
from env.e2e.v4b_eval import _log_softmax, _logsigmoid, rescore
from env.e2e.v4b_stage2 import (CFG, CONFIG, EQ, NAMES, NTEST, ROOT, TEST, metadata,
                                metrics_summary, score_one, verify_choices, write_arrays)

OUT = ROOT.parent/'navsim_v4b_plateau'
METHODS = ['plateau', 'steep']
CAL = ROOT/'calibration.json'
LOCK = OUT/'lock.json'


def guard():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run with CPU visibility only and assertions on')


def nonroad(c):
    w = CFG['energy']
    col, hw = np.moveaxis(_logsigmoid(c['z_safe'][..., 1:]), -1, 0)
    return (w['alpha_col']*col + w['alpha_hw']*hw - w['w_jerk']*c['jerk_norm'].astype(float)
            + w['w_im']*_log_softmax(c['z_im']) + w['w_prog']*c['progress'].astype(float))


def road(margin, gamma, m_offset, m_safe=None):
    logp = _logsigmoid(gamma*(np.asarray(margin, dtype=float)-m_offset))
    if m_safe is not None:
        logp = np.minimum(0., logp - _logsigmoid(np.float64(gamma*(m_safe-m_offset))))
    return CFG['energy']['alpha_road']*logp


def grid():
    steep = [dict(gamma=g, m_offset=m) for g, m in product((10, 15, 20), (-.15, -.10, -.05))]
    flat = [dict(**p, m_safe=s) for p in steep + [dict(gamma=g, m_offset=0.) for g in (6, 8, 10, 15, 20)]
            for s in (.15, .20, .25)]
    return dict(plateau=flat, steep=steep)


def select(c, specs):
    base, margin = nonroad(c), c['road_M_hat']
    return np.column_stack([(base + road(margin, **p)).argmax(1) for p in specs])


def verify_grid():
    x = np.linspace(-2., 2., 1001)
    for p in grid()['plateau']:
        a = np.sort(np.append(x, p['m_safe']))
        z = road(a, **p)
        assert np.isfinite(z).all() and (np.diff(z) >= 0).all()
        EQ(z[a >= p['m_safe']], 0.)
        assert (z[a < p['m_safe']] < 0).all()
        sig = lambda v: 1./(1. + np.exp(-p['gamma']*(v-p['m_offset'])))
        np.testing.assert_allclose(np.exp(z/CFG['energy']['alpha_road']),
                                   np.minimum(1., sig(a)/sig(p['m_safe'])), rtol=1e-13)


def checked_cal():
    cal = read(CAL)
    assert cal['best']['epoch'] == 7 and cal['split'] == 'navtrain-val'
    assert cal['config_sha256'] == digest(CONFIG) and cal['grid_sha256'] == digest(ROOT/'grid.npz')
    assert cal['calibrated'] == dict(gamma=6, m_offset=0.)
    return cal


def get_lock():
    lock = read(LOCK)
    assert lock['calibration'] == digest(CAL) and lock['source'] == digest(__file__)
    assert digest(OUT/'val.npz') == lock['val_sha256']
    for method, params in grid().items():
        rows = [r for r in lock['rows'] if r['method'] == method]
        assert [r['params'] for r in rows] == params
        assert max(rows, key=lambda r: r['metrics']['PDMS'])['params'] == lock[method]
    return lock


def evaluate(c, records, choices, cached, metrics, workers):
    EQ(c['tokens'], [r['token'] for r in records])
    table = {(i, k): m for i, row in enumerate(cached) for k, m in zip(row, metrics[i], strict=True)}
    for i in np.linspace(0, len(records)-1, 5, dtype=int):
        k = cached[i, -1]
        check = score_one((records[i], c['poses'][i, k]))
        np.testing.assert_allclose(check, table[i, k], rtol=0, atol=1e-12)
    needed = [(i, k) for i, row in enumerate(choices) for k in np.unique(row) if (i, k) not in table]
    print('Five official replays passed. New pairs:', len(needed), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(needed), 2048):
            batch = needed[start:start+2048]
            jobs = ((records[i], c['poses'][i, k]) for i, k in batch)
            table.update(zip(batch, pool.map(score_one, jobs, chunksize=5), strict=True))
            print('v1 scored', start+len(batch), '/', len(needed), flush=True)
    return np.asarray([[table[i, k] for k in row] for i, row in enumerate(choices)]), len(needed)


def val(workers):
    from env.e2e.v5a_val import val_records
    verify_grid()
    cal = checked_cal()
    records = val_records(dict(CFG, v4_config='configs/e2e/navsim_v4_kinematic.json'))
    path = ROOT/'epoch_7/candidates.npz'
    assert digest(path) == cal['best']['candidates_sha256']
    with np.load(path) as f:
        c = dict(f)
    verify_choices(c, [r['token'] for r in records])
    with np.load(ROOT/'grid.npz') as f:
        EQ(f['names'], NAMES)
        EQ(f['tokens'], c['tokens'])
        cached, metrics = f['selected'], f['metrics']
    ref = [r['params'] for r in cal['grid']].index(cal['calibrated'])
    EQ(select(c, [cal['calibrated']])[:, 0], cached[:, ref])
    specs = [(name, p) for name, group in grid().items() for p in group]
    chosen = select(c, [p for _, p in specs])
    for j, (name, p) in enumerate(specs):
        if name == 'steep':
            EQ(chosen[:, j], rescore(c, **CFG['energy'], **p))
    scores, new = evaluate(c, records, chosen, cached, metrics, workers)
    rows = [dict(method=name, params=p, col=j, changed_vs_cal=int((chosen[:, j] != cached[:, ref]).sum()),
                 **metrics_summary(scores[:, j])) for j, (name, p) in enumerate(specs)]
    winners = {}
    for name in METHODS:
        best = max((r for r in rows if r['method'] == name), key=lambda r: r['metrics']['PDMS'])
        winners[name] = best['params']
        print('Locked', name, best)
    OUT.mkdir(exist_ok=True)
    sha = write_arrays(OUT/'val.npz', tokens=c['tokens'], logs=[r['log'] for r in records],
                       names=NAMES, selected=chosen, metrics=scores, calibrated=metrics[:, ref])
    immutable_json(LOCK, dict(split='navtrain-val', source=digest(__file__), calibration=digest(CAL),
                              val_sha256=sha, rows=rows, new_pairs=new, **winners))


def shards(folder, tokens, plan=None):
    cal = checked_cal()
    parts = []
    for rank in range(8):
        path = folder/f'rank_{rank}.npz'
        meta = read(path.with_suffix('.json'))
        assert meta['sha256'] == digest(path)
        if plan is not None:
            assert meta['plan'] == plan and meta['checkpoint'] == cal['best']['checkpoint_sha256']
        else:
            assert meta['calibration'] == digest(CAL)
        with np.load(path) as f:
            EQ(f['index'], np.arange(rank, len(tokens), 8))
            parts.append(dict(f))
    order = np.concatenate([p['index'] for p in parts]).argsort()
    c = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    verify_choices(c, tokens)
    return c


def test(workers):
    from navsim.common.dataloader import MetricCacheLoader
    lock = get_lock()
    tokens, logs, target, _ = metadata()
    c = shards(TEST, tokens)
    assert read(TEST/'frozen.json')['predictions_sha256'] == digest(TEST/'predictions.npz')
    with np.load(TEST/'predictions.npz') as f:
        EQ(f['tokens'], tokens)
        EQ(f['logs'], logs)
        EQ(f['methods'], ['default', 'calibrated'])
        cached, metrics = f['selected'], f['metrics']
        EQ(c['poses'][np.arange(NTEST)[:, None], cached], f['poses'])
    EQ(select(c, [checked_cal()['calibrated']])[:, 0], cached[:, 1])
    sel = select(c, [lock[m] for m in METHODS])
    poses = c['poses'][np.arange(NTEST)[:, None], sel]
    ade = np.linalg.norm(poses[..., :2]-target[:, None, :, :2].astype(float), axis=-1).mean(-1)
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens)
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    scores, new = evaluate(c, records, sel, cached, metrics, workers)
    v1 = {m: metrics_summary(scores[:, j]) for j, m in enumerate(METHODS)}
    out = OUT/'navtest'
    out.mkdir(exist_ok=True)
    sha = write_arrays(out/'predictions.npz', tokens=tokens, logs=logs, methods=METHODS, poses=poses,
                       ade=ade, pdms=scores[..., 6], selected=sel, metrics=scores, names=NAMES)
    immutable_json(out/'frozen.json', dict(methods=METHODS, predictions_sha256=sha, frames=NTEST, logs=136,
                   lock=digest(LOCK), new_pairs=new, v1=v1))
    print(v1)


if __name__ == '__main__':
    guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['val', 'test'])
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()
    {'val': val, 'test': test}[args.action](args.workers)
