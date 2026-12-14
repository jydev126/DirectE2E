"""Post-training val only. Read the existing metric index and score exactly the EMA geometry passes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from env.e2e.v3_data import read, save, sha, manifest
from env.e2e.v3_val import auc

NAMES = ('NC', 'DAC', 'EP', 'TTC', 'Comfort', 'DDC', 'PDMS')
GRID = [(p, i) for p in (0., .05, .10, .15, .25) for i in (.05, .10, .20)]
BASELINE = dict(zero=.1597, DAC_zero=.1148, NC_zero=.0508, TTC_zero=.1217,
                mean_PDMS=.7394, oracle=.9778, selected=.8694)


def score_one(job):
    from env.navsim.eval_all64_pdms import _score_token_all64
    row, poses = job
    if sha(row['path']) != row['sha256']:
        raise ValueError('Metric cache identity drift')
    token, metric = _score_token_all64((row['token'], row['path'], poses))
    if token != row['token'] or metric.shape != (64, 7) or not np.isfinite(metric).all():
        raise ValueError('Invalid official result')
    return metric


def score_epoch(path, records, tokens):
    meta = read(path/'geometry.json')
    assert sha(path/'candidates.npz') == meta['candidates_sha256']
    with np.load(path/'candidates.npz') as data:
        v = dict(data)
    assert v['tokens'].tolist() == tokens
    assert np.array_equal(v['selected'], v['score'].argmax(1))
    metrics = np.empty((18179, 64, 7), np.float32)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=24) as pool:
        for i in range(0, len(records), 512):
            jobs = zip(records[i:i+512], v['poses'][i:i+512], strict=True)
            metrics[i:i+512] = np.stack(list(pool.map(score_one, jobs, chunksize=4)))
            print(path, min(i+512,len(records)), time.perf_counter()-start, flush=True)
    np.savez(path/'official.npz', metrics=metrics, tokens=v['tokens'], names=NAMES)
    s = metrics[..., -1]
    health = dict(zero=float((s==0).mean()), DAC_zero=float((metrics[...,1]==0).mean()),
                  NC_zero=float((metrics[...,0]==0).mean()), TTC_zero=float((metrics[...,3]==0).mean()),
                  mean_PDMS=float(s.mean(dtype=np.float64)), oracle=float(s.max(1).mean(dtype=np.float64)),
                  selected=float(s[np.arange(len(v['selected'])), v['selected']].mean(dtype=np.float64)))
    result = dict(epoch=meta['epoch'], health=health, frames=len(s), seconds=time.perf_counter()-start,
                  sha256=sha(path/'official.npz'), checkpoint_sha256=meta['checkpoint_sha256'],
                  candidates_sha256=meta['candidates_sha256'])
    save(path/'official.json', result)
    return result


def compare(v, m, logs):
    n = len(m)
    rows = np.arange(n)
    scores = [v['fixed'] + wi*v['log_im'] + wp*v['progress'] for wp,wi in GRID]
    chosen = np.stack([s.argmax(1) for s in scores])
    default = v['selected']
    assert np.array_equal(chosen[GRID.index((0.,.1))], default)
    values = m[rows[None],chosen,6].astype(np.float64)
    groups = np.random.default_rng(0).permutation(np.unique(logs))
    fold = np.full(n, -1)
    oof = np.full(n, -1)
    decisions = []
    for i, group in enumerate(np.array_split(groups, 5)):
        held = np.isin(logs, group)
        assert (fold[held] == -1).all() and not (set(logs[held]) & set(logs[~held]))
        avg = values[:, ~held].mean(1)
        best = int(avg.argmax())
        fold[held] = i
        oof[held] = chosen[best, held]
        decisions.append(dict(fold=i, logs=group.tolist(), frames=int(held.sum()),
                              fit_means=avg.tolist(), w_prog=GRID[best][0], w_im=GRID[best][1]))
    assert (fold>=0).all() and (oof>=0).all()
    speed = np.linalg.norm(v['ego'][:,:2].astype('d'), axis=1)
    masks = {'all': speed>=0, '<0.5':speed<.5, '0.5-5':(speed>=.5)&(speed<5),
             '5-10':(speed>=5)&(speed<10), '>=10':speed>=10}
    def summarize(indices):
        selected = m[rows, indices].astype('d')
        ade = v['ade'][rows,indices].astype('d')
        return {k:dict(n=int(mask.sum()), ADE=float(ade[mask].mean()), **dict(zip(NAMES, selected[mask].mean(0).tolist())))
                for k,mask in masks.items() if mask.any()}
    a = {name:auc(v['z_safe'][...,i], m[...,j]==1) for i,j,name in
         ((0,1,'road_DAC'),(1,0,'col_NC'),(2,3,'hw_TTC'))}
    a['col_NC_nonzero'] = auc(v['z_safe'][...,1], m[...,0]>0)
    return dict(default=summarize(default), oof=summarize(oof), auc=a, grid=GRID, folds=decisions), fold, oof


def main(args):
    cfg = read(args.config)
    assert read(args.work / 'train/completed.json') == dict(epoch=12, updates=31920, ema_updates=31920)
    rows = manifest(cfg['manifests'], 'val')
    index = read(args.metric/'token_index.json')
    assert index['model_independent'] and index['counts'] == dict(train=85109, val=18179)
    records = [r for r in index['records'] if r['split']=='val']
    assert len(records)==18179 and sum(r['readonly_reference'] for r in records)==1069
    for r, row in zip(records, rows, strict=True):
        assert r['path'] == row['metric_cache'] and r['token']==row['token'] and r['log']==row['log']
        assert Path(r['path']).parent.name == r['token'] and 'navtest' not in r['path'].lower()
    tokens = [r['token'] for r in rows]
    logs = np.array([r['log'] for r in rows])
    geometry = [read(args.eval/f'epoch_{ep}/geometry.json') for ep in cfg['val_epochs']]
    assert all(x['frames']==18179 and x['manifest_sha256']==sha(Path(cfg['manifests'])/'val_manifest.json')
               and x['checkpoint_sha256']==sha(args.work/f"train/epoch_{x['epoch']}.pth") for x in geometry)
    best_geo = max(geometry, key=lambda x:x['selected_safe'])['epoch']
    official = [score_epoch(args.eval/f'epoch_{ep}', records, tokens) for ep in sorted({8,10,12,best_geo})]
    best = max(official, key=lambda x:x['health']['selected'])
    path = args.eval/f"epoch_{best['epoch']}"
    with np.load(path/'candidates.npz') as data, np.load(path/'official.npz') as scored:
        assert data['tokens'].tolist() == scored['tokens'].tolist() == tokens
        result, fold, idx = compare(dict(data), scored['metrics'], logs)
    assert abs(best['health']['selected']-result['default']['all']['PDMS']) < 1e-10
    np.savez(args.eval/'oof.npz', tokens=tokens, fold=fold, selected=idx)
    save(args.eval/'official_summary.json', dict(best_epoch=best['epoch'], geometry_best=best_geo,
         geometry=geometry, official=official, baseline=BASELINE, best=best, metric_index_sha256=sha(args.metric/'token_index.json'),
         workers=24, **result))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('config','work','eval','metric'):
        p.add_argument('--'+arg, required=True, type=Path)
    main(p.parse_args())
