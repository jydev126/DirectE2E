"""Stage 1 smoke/full audits. Never use navtest for scorer fitting or selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from env.e2e.listwise_cache import (METRICS, atomic_json, binding, chunks, digest,
                                   load_shard, manifest, read)


def collect(a):
    data = manifest(a.manifest)
    bind = binding(a.manifest, a.tf32, a.batch_size)
    arrays, inventory = [], []
    for sid, rr in enumerate(chunks(data['records'], data['shard_size'])):
        toks = [r['token'] for r in rr]
        raw = a.raw / f'shard_{sid:05d}.npz'
        if load_shard(raw, bind, toks) is None:
            raise ValueError(f'Missing raw {raw}')
        path = a.scored / raw.name
        z = load_shard(path, dict(**bind, raw_sha256=digest(raw)), toks, scored=True)
        if z is None:
            raise ValueError(f'Missing score {path}')
        arrays.append(z)
        inventory.append(dict(raw=str(raw), raw_sha256=digest(raw), scored=str(path), scored_sha256=digest(path)))
    all_arrays = {k: np.concatenate([z[k] for z in arrays]) for k in arrays[0] if k != 'metric_names'}
    if all_arrays['tokens'].tolist() != [r['token'] for r in data['records']]:
        raise ValueError('Merged coverage mismatch')
    return data, all_arrays, inventory


def old_score(item):
    from env.navsim.eval_all64_pdms import _score_token_all64
    return _score_token_all64(item)


def single_score(item):
    from env.e2e.navsim_scorer_experiments import _official_one, FIELDS
    result = _official_one(item)
    return result['token'], np.array([result[f] for f in FIELDS])


def smoke(a):
    start = time.perf_counter()
    data, z, inventory = collect(a)
    if data['split'] != 'smoke' or len(z['tokens']) != 64:
        raise ValueError('Requires exactly the fixed 64-token smoke manifest')
    ref = np.load(data['identity']['reference'], allow_pickle=False)
    lookup = {t: i for i, t in enumerate(ref['tokens'])}
    ids = [lookup[t] for t in z['tokens']]
    xy = np.abs(z['poses64'][..., :2] - ref['poses64'][ids, ..., :2])
    diff = z['poses64'][..., 2] - ref['poses64'][ids, ..., 2]
    yaw = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
    old_jobs = [(r['token'], r['metric_cache'], p) for r, p in
                zip(data['records'], ref['poses64'][ids], strict=True)]
    chosen = z['selected'].astype(int); rows = np.arange(64)
    jobs = [(r['token'], r['metric_cache'], p) for r, p in
            zip(data['records'], z['poses64'][rows, chosen], strict=True)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        old = list(pool.map(old_score, old_jobs, chunksize=2))
        top = list(pool.map(single_score, jobs, chunksize=2))
    if [r[0] for r in old] != z['tokens'].tolist() or [r[0] for r in top] != z['tokens'].tolist():
        raise ValueError('Official scorer token mismatch')
    same = np.stack([r[1] for r in old])
    top_metrics = np.stack([r[1] for r in top])
    old_m = ref['metrics'][ids].astype(np.float64)
    new_m = z['metrics'].astype(np.float64)
    old_selected = ref['selected'][ids].astype(int)
    freeze = read(a.raw / 'freeze_gate.json')
    result = dict(identity_sha256=data['identity_sha256'], samples=64, logs=len(set(z['log_names'])),
        max_xy_diff=float(xy.max()), p99_xy_diff=float(np.quantile(xy, .99)),
        max_xy_l2=float(np.linalg.norm(z['poses64'][..., :2]-ref['poses64'][ids, ..., :2], axis=-1).max()),
        max_wrapped_yaw_diff=float(yaw.max()),
        same_candidates_max_subscore_error=float(np.abs(same-old_m).max()),
        independent_top1_max_error=float(np.abs(top_metrics-new_m[rows, chosen]).max()),
        oracle_mean_delta=float(new_m[..., 6].max(-1).mean()-old_m[..., 6].max(-1).mean()),
        native_top1_mean_delta=float(new_m[rows, chosen, 6].mean()-old_m[rows, old_selected, 6].mean()),
        fixed_old_index_mean_delta=float(new_m[rows, old_selected, 6].mean()-old_m[rows, old_selected, 6].mean()),
        native_selection_changed=int((chosen != old_selected).sum()),
        freeze=freeze, all_finite=bool(np.isfinite(new_m).all()), metric_names=list(METRICS),
        reference_sha256=digest(data['identity']['reference']), manifest_sha256=digest(a.manifest),
        inventory=inventory, seconds=time.perf_counter()-start)
    result['checks'] = dict(freeze=freeze['passed'], max_xy=result['max_xy_diff'] < .005,
        p99_xy=result['p99_xy_diff'] < .001, yaw=result['max_wrapped_yaw_diff'] < .005,
        same_candidates=result['same_candidates_max_subscore_error'] < 1e-6,
        independent_top1=result['independent_top1_max_error'] < 1e-6,
        oracle=abs(result['oracle_mean_delta']) < 1e-4,
        native_top1=abs(result['native_top1_mean_delta']) < 1e-4, finite=result['all_finite'])
    result['passed'] = all(result['checks'].values())
    atomic_json(a.out, result)
    print(json.dumps(result, indent=2), flush=True)
    if not result['passed']:
        raise ValueError('Smoke failed; run matched 8-token non-TF32 attribution before any full work')


def distribution(x):
    x = np.asarray(x, np.float64)
    return dict(count=int(x.size), mean=float(x.mean()), std=float(x.std()), min=float(x.min()), max=float(x.max()),
                quantiles=dict(zip(('p01','p05','p25','p50','p75','p95','p99'),
                                   np.quantile(x, [.01,.05,.25,.5,.75,.95,.99]).tolist())),
                zero_fraction=float((x == 0).mean()), one_fraction=float((x == 1).mean()))


def full(a):
    data, z, inventory = collect(a)
    expected = {'train': 85109, 'val': 18179}.get(data['split'])
    if len(z['tokens']) != expected:
        raise ValueError('Not a complete train/val split')
    rows = np.arange(expected); oracle = z['metrics'][..., 6].argmax(-1)
    result = dict(split=data['split'], expected=expected, covered=expected, coverage=1.,
        logs=len(set(z['log_names'])), duplicate_tokens=0, all_finite=True,
        identity_sha256=data['identity_sha256'], manifest_sha256=digest(a.manifest),
        metric_names=list(METRICS),
        oracle={name: float(z['metrics'][rows, oracle, j].astype(np.float64).mean()) for j,name in enumerate(METRICS)},
        native={name: float(z['metrics'][rows, z['selected'], j].astype(np.float64).mean()) for j,name in enumerate(METRICS)},
        all64={name: distribution(z['metrics'][..., j]) for j,name in enumerate(METRICS)},
        ade_all64=distribution(z['ade']), ade_best=distribution(z['ade'].min(-1)),
        inventory=inventory, metric_cache_files=expected, metric_cache_bytes=0, metric_cache_inputs=[])
    for r, sha in zip(data['records'], z['metric_cache_sha256'], strict=True):
        p = Path(r['metric_cache'])
        if digest(p) != sha:
            raise ValueError(f'Metric cache content changed: {p}')
        result['metric_cache_bytes'] += p.stat().st_size
        result['metric_cache_inputs'].append(dict(token=r['token'], path=str(p), sha256=str(sha), reused=r['reused_metric']))
    result['passed'] = True
    atomic_json(a.out, result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('inventory','metric_cache_inputs')},indent=2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['smoke','full'])
    for key in ('manifest','raw','scored','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--tf32',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    globals()[a.action](a)


if __name__ == '__main__':
    main()
