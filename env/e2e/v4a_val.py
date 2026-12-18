"""Paired NAVSIM v1.1 selected-path evaluation on the exact V4 validation manifest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from env.e2e.v4a_policy import AUTO, SUFFIX, read, save, sha, evaluation
from env.e2e.v5a_val import NAMES, baseline, score_one, val_records

BASE = 'configs/e2e/navsim_v4_kinematic.json'
EMA = 'bf3a9bdd51140004358631190a221444f2e175cb467eeb8a3398ab182aec5ba3'
BINS = ['<0.5', '0.5–<5', '5–<10', '10–<12', '≥12']


def reference():
    cfg = read(BASE)
    cfg.update(v4_config=BASE, v4_ema_sha256=EMA)
    records = val_records(cfg)
    scores, speed = baseline(cfg, records)
    source = Path(cfg['eval_dir'])/'epoch_8'
    with np.load(source/'candidates.npz') as c, np.load(source/'official.npz') as m:
        ids = np.arange(len(records)), c['selected']
        data = dict(tokens=c['tokens'], logs=np.array([r['log'] for r in records]), speed=speed,
                    poses=c['poses'][ids], selected=ids[1], ade=c['ade'][ids], metrics=m['metrics'][ids].astype('d'))
    np.testing.assert_array_equal(scores, data['metrics'][:, -1])
    if (len(set(data['tokens'])) != 18179 or abs(scores.mean()-.8946062478106882) > 1e-8
            or not np.isfinite(speed).all() or (speed < 0).any()):
        raise ValueError('V4 baseline identity mismatch')
    return records, data


def slices(speed, pdms, epdms=None):
    ids = np.searchsorted([.5, 5, 10, 12], speed, side='right')
    values = {}
    for key, mask in [('all', speed >= 0), *((key, ids == i) for i, key in enumerate(BINS))]:
        row = dict(n=int(mask.sum()), pdms=float(pdms[mask].mean()), pdms_zero=int((pdms[mask] == 0).sum()))
        if epdms is not None:
            row.update(epdms=float(epdms[mask].mean()), epdms_zero=int((epdms[mask] == 0).sum()))
        values[key] = row
    assert [values[k]['n'] for k in BINS] == [1152, 7100, 8634, 999, 294]
    return values


def summarize(data):
    metrics = data['metrics']
    if metrics.shape != (18179, 7) or not np.isfinite(metrics).all():
        raise ValueError('Invalid or incomplete v1 validation result')
    values = dict(zip(NAMES, metrics.mean(axis=0, dtype='d').tolist()))
    return dict(val_score=values['PDMS'], metrics=values, slices=slices(data['speed'], metrics[:, -1]))


def score(path, probe=False, world=4):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError('Use a CPU-only process')
    records, base = reference()
    if probe:
        ids = [0, 1, 5000, 17000]
        actual = np.array([score_one((records[i], base['poses'][i])) for i in ids])
        np.testing.assert_allclose(actual, base['metrics'][ids], atol=1e-6, rtol=0)
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path/'v4.npz', **base)
        result = dict(passed=True, replayed=ids, **summarize(base), sha256=sha(path/'v4.npz'))
        save(path/'v1_probe.json', result)
        return result
    pred = {k: np.empty_like(base[k]) for k in ('poses', 'selected', 'ade')}
    for rank in range(world):
        ids = np.arange(rank, len(records), world)
        with np.load(path/f'rank_{rank}.npz') as part:
            np.testing.assert_array_equal(part['index'], ids)
            np.testing.assert_array_equal(part['tokens'], base['tokens'][ids])
            for key, arr in pred.items():
                if arr[ids].shape != part[key].shape or not np.isfinite(part[key]).all():
                    raise ValueError(f'Invalid predictions in shard {rank}')
                arr[ids] = part[key]
    if (pred['selected'] < 0).any() or (pred['selected'] >= 64).any():
        raise ValueError('Invalid candidate ID')
    with ProcessPoolExecutor(max_workers=16) as pool:
        jobs = zip(records, pred['poses'], strict=True)
        stats = np.asarray(list(pool.map(score_one, jobs, chunksize=8)), dtype='d')
    data = dict(**pred, metrics=stats, speed=base['speed'], tokens=base['tokens'], logs=base['logs'])
    result = summarize(data)
    np.savez(path/'scores.npz', **data, names=NAMES)
    result['scores_sha256'] = sha(path/'scores.npz')
    save(path/'metrics.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=SUFFIX)
    parser.add_argument('--epoch')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(score(AUTO/'val_probe', True)))
    else:
        assert args.epoch in {'best', *(f'epoch_{i}' for i in range(1, 13))}
        print(json.dumps(score(evaluation(args.mode)/args.epoch)))
