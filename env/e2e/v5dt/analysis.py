"""Frozen candidate analysis. Pair on natural logs, never on individual timestamps."""
from concurrent.futures import ProcessPoolExecutor
import lzma
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from env.e2e.listwise_cache import immutable_json
from env.e2e.v4b_stage2 import META, NAMES, metrics_summary, write_arrays
from env.e2e.v5b_navtest import metadata
from .common import EVAL, config, read, save, sha
from .evaluate import METHODS, binding, merge


def first_exit(cache, poses, raw, tracked):
    import shapely as sh
    from env.e2e import v3_road_dac as geom
    ego = cache.ego_state
    def array(tr):
        return geom.get_trajectory_as_array(tr, geom.SAMPLING, ego.time_point)
    opened = np.stack([array(geom.transform_trajectory(geom.Trajectory(poses=p), ego)) for p in poses])
    # Both actual RK2 rollout and original submission knots, followed by the official interpolant and LQR.
    local = np.concatenate((raw, poses), 1).astype('d')
    yaw = ego.rear_axle.heading
    c, s = np.cos(yaw), np.sin(yaw)
    local[..., :2] = local[..., :2] @ [[c,s],[-s,c]]+ego.rear_axle.serialize()[:2]
    local[..., 2] += yaw
    coords = np.concatenate([geom.corners(x) for x in (local,opened,tracked)], 1)
    area = cache.drivable_area_map
    tree = sh.STRtree([area._geometries[k] for k in area.get_indices_of_map_type(geom.LAYERS)])
    outside = np.ones(coords.shape[:-1], bool)
    outside.ravel()[tree.query(sh.points(coords.reshape(-1,2)), predicate='within')[0]] = False
    first = []
    for arr, times in zip(np.split(outside.any(-1), [40,48,89], 1),
                          [np.arange(1,41)/10, np.arange(1,9)/2, np.arange(41)/10, np.arange(41)/10]):
        first.append(np.where(arr.any(1), times[arr.argmax(1)], -1.))
    return np.stack(first, -1)


def all64(job):
    from env.navsim.eval_all64_pdms import _score_token_all64
    token, path, poses, raw = job
    key, table, simulated = _score_token_all64((token, path, poses), return_states=True)
    assert key == token and table.shape == (64, 7) and np.isfinite(table).all()
    with lzma.open(path, 'rb') as f:
        times = first_exit(pickle.load(f), poses, raw, simulated)
    np.testing.assert_array_equal(times[:, 3] < 0, table[:, 1].astype(bool))
    return table, times


def navtest():
    from navsim.common.dataloader import MetricCacheLoader
    from env.e2e.v5b_val import score_one
    from pathlib import Path
    meta = metadata(SimpleNamespace(meta=META), config())
    tokens, logs = meta['tokens'], meta['log_names']
    root = EVAL/'navtest'
    data = merge(root, tokens)
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens) and all(Path(paths[t]).parents[2].name == log for t,log in zip(tokens,logs))
    records = [dict(token=t, path=str(paths[t]), sha256=sha(paths[t])) for t in tokens]
    poses = np.stack([data[k+'_poses'] for k in METHODS], 1)
    sel = np.stack([data[k+'_selected'] for k in METHODS], 1)
    with ProcessPoolExecutor(24) as pool:
        scores = np.stack([list(pool.map(score_one, zip(records, batch), chunksize=8))
                           for batch in poses.swapaxes(0, 1)], 1)
        for k in ('single','full'):
            jobs = zip(tokens, [paths[t] for t in tokens], data[k+'_candidates'], data[k+'_traj_40'])
            table, times = map(np.stack, zip(*pool.map(all64, jobs, chunksize=4)))
            for method in (k, k+'_to_'+('full' if k == 'single' else 'single')):
                j = METHODS.index(method)
                np.testing.assert_allclose(scores[:,j], table[np.arange(len(tokens)),sel[:,j]], atol=1e-6)
            write_arrays(root/f'{k}_all64.npz', tokens=tokens, metrics=table, first_exit=times,
                         stages=['rk2','knots','interpolated','tracked'])
    ade = np.linalg.norm(poses[..., :2]-meta['target'][:,None,:,:2], axis=-1).mean(-1)
    digest = write_arrays(root/'predictions.npz', tokens=tokens, logs=logs, methods=METHODS, poses=poses, ade=ade,
                          pdms=scores[...,6], selected=sel, metrics=scores, names=NAMES)
    immutable_json(root/'frozen.json', dict(lock=binding(), predictions_sha256=digest, methods=METHODS,
                   frames=len(tokens), logs=len(set(logs)), v1={k:metrics_summary(scores[:,i])
                   for i,k in enumerate(METHODS)}, pools={k:sha(root/f'{k}_all64.npz') for k in ('single','full')}))


def auc(scores, y):
    y = np.asarray(y, bool)
    n = y.sum(-1)
    numerator = (rankdata(scores, axis=-1)*y).sum(-1)-n*(n+1)/2
    denom = n*(scores.shape[-1]-n)
    return numerator/np.where(denom == 0, np.nan, denom)


def summarize(a):
    return dict(n=int(np.isfinite(a).sum()), mean=float(np.nanmean(a))) if np.isfinite(a).any() else dict(n=0)


def paired(logs, left, right):
    _, ids = np.unique(logs, return_inverse=True)
    values = left-right
    valid = np.isfinite(values)
    sums = np.bincount(ids[valid], weights=values[valid], minlength=ids.max()+1)
    counts = np.bincount(ids[valid], minlength=len(sums))
    if counts.sum() == 0:
        return dict(n=0)
    draw = np.random.default_rng(0).integers(len(sums), size=(2000,len(sums)))
    denom = counts[draw].sum(1)
    delta = sums[draw].sum(1)/np.where(denom,denom,np.nan)
    return dict(n=int(valid.sum()), logs=int((counts > 0).sum()), delta=float(sums.sum()/counts.sum()),
                ci95=np.nanpercentile(delta, [2.5,97.5]).tolist())


def pooled_bootstrap(logs, scores, labels):
    """Exact log bootstrap of pooled AUROC using pair counts between logs."""
    _, ids = np.unique(logs, return_inverse=True)
    n = int(ids.max()+1)
    pairs = np.zeros((n, n), dtype='d')
    positives, negatives = [], []
    for i in range(n):
        z, y = scores[ids == i], labels[ids == i].astype(bool)
        positives.append(z[y])
        negatives.append(np.sort(z[~y]))
    for i, pos in enumerate(positives):
        for j, neg in enumerate(negatives):
            pairs[i,j] = (np.searchsorted(neg, pos, 'left').sum()+np.searchsorted(neg, pos, 'right').sum())*.5
    counts = np.array([list(map(len, group)) for group in (positives, negatives)])
    np.testing.assert_allclose(pairs.sum()/counts.sum(1).prod(), auc(scores.ravel(), labels.ravel()))
    draw = np.random.default_rng(0).integers(n, size=(2000,n))
    weights = np.stack([np.bincount(row, minlength=n) for row in draw])
    denom = (weights @ counts.T).prod(1)
    return ((weights @ pairs)*weights).sum(1)/np.where(denom, denom, np.nan)


def report():
    root = EVAL/'navtest'
    frozen = read(root/'frozen.json')
    assert frozen['predictions_sha256'] == sha(root/'predictions.npz')
    with np.load(root/'predictions.npz') as f:
        tokens, logs, metrics = f['tokens'], f['logs'], f['metrics']
    data = merge(root, tokens)
    results = dict(inference_only=True, v1=frozen['v1'], v2={}, pools={}, paired={})
    by_method, draws = {}, {}
    for j, method in enumerate(METHODS):
        csv = pd.read_csv(root/f'{method}.csv', dtype={'token':str}).set_index('token').loc[tokens]
        assert len(csv) == len(tokens) and np.array_equal(csv.log_name, logs)
        v2 = {k:csv[k].to_numpy() for k in ('DAC','NC','TTC','EP','EC','EPDMS')}
        results['v2'][method] = {k:summarize(x) for k,x in v2.items()}
        fields = {**dict(zip(NAMES, metrics[:,j].T)), 'zero':(metrics[:,j,-1]==0).astype(float),
                  **{'v2_'+k:v for k,v in v2.items()}}
        by_method[method] = fields
    for key in ('single','full'):
        assert sha(root/f'{key}_all64.npz') == frozen['pools'][key]
        with np.load(root/f'{key}_all64.npz') as f:
            EQ = np.testing.assert_array_equal
            EQ(f['tokens'],tokens)
            table, times = f['metrics'], f['first_exit']
            stages = f['stages'].tolist()
        oracle = table[...,6].max(1)
        info = dict(oracle_pdms=float(oracle.mean()), coverage_gt_09=float((oracle > .9).mean()),
                    candidate_zero=float((table[...,6]==0).mean()), rank={})
        by_method[key].update(oracle=oracle, covered=(oracle > .9).astype(float))
        swapped = key+'_to_'+('full' if key == 'single' else 'single')
        for m in (key,swapped):
            z = data[m+'_z_safe'][...,0]
            y = table[...,1]
            within = auc(z, y)
            exits = times[np.arange(len(tokens)), data[m+'_selected']]
            info['rank'][m] = dict(road_auc=float(auc(z.ravel(), y.ravel())), within=summarize(within),
                first_exit={k:dict(n=int((v>=0).sum()), histogram_100ms=np.bincount(
                        np.rint(v[v>=0]*10).astype(int), minlength=41).tolist())
                        for k,v in zip(stages, exits.T)},
                tracked_only=int(((exits[:,3]>=0) & (exits[:,2]<0)).sum()),
                interpolation_only=int(((exits[:,2]>=0) & (exits[:,1]<0)).sum()))
            by_method[m]['within_road_auc'] = within
            draws[m] = pooled_bootstrap(logs, z, y)
            by_method[m].update({k+'_exit': (v >= 0).astype(float) for k, v in zip(stages, exits.T)})
        results['pools'][key] = info
    for a,b in [('full','single'), ('full','rays'), ('rays','glob'), ('glob','off'),
                ('single_to_full','single'), ('full','full_to_single')]:
        results['paired'][a+' minus '+b] = {k:paired(logs,by_method[a][k],by_method[b][k])
            for k in sorted(by_method[a].keys() & by_method[b].keys())}
        if a in draws and b in draws:
            results['paired'][a+' minus '+b]['road_auc_ci95'] = np.nanpercentile(
                draws[a]-draws[b], [2.5,97.5]).tolist()
    hard = EVAL/'navhard/full'
    results['navhard'] = read(hard/'summary.json')
    frames = {}
    for name in ('full','off','rays','glob'):
        df = pd.read_csv(hard/name/'tokens.csv', dtype={'token': str}).set_index('token').sort_index()
        frames[name] = df[df.stage == 2]
    for a,b in [('full','rays'),('rays','glob'),('glob','off'),('full','off')]:
        x,y = frames[a],frames[b]
        assert x.index.equals(y.index) and x.log_name.equals(y.log_name)
        results['paired']['navhard S2 equal '+a+' minus '+b] = {
            k:paired(x.log_name.to_numpy(), x[k].to_numpy(), y[k].to_numpy())
            for k in ('NC','DAC','TTC','EP','EC','EPDMS')}
    save(EVAL/'analysis.json', results)


if __name__ == '__main__':
    report()
