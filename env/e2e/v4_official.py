"""Manual post-training val only. Never launched by the training driver. Read the existing metric index and score exactly the EMA geometry passes."""
import argparse
from pathlib import Path
import numpy as np
from env.e2e.v3_official import score_epoch, NAMES
from env.e2e.v3_data import read, save, sha, manifest
from env.e2e.v4_val import auc

GRID = [(p, i) for p in (0., .05, .10, .15, .25) for i in (.03, .05, .10, .20)]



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
    assert args.work==Path(cfg['work_dir'])==Path('work_dirs/e2e/navsim_v4_kinematic')
    assert args.eval==Path(cfg['eval_dir'])==Path('eval_results/e2e/navsim_v4_kinematic')
    assert args.metric/'token_index.json'==Path(cfg['metric_index'])==Path('work_dirs/navsim/metric_cache_navtrain/token_index.json')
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
    best_geo = max(geometry, key=lambda x:x['road_col_safe'])['epoch']
    if any((args.eval/f'epoch_{ep}/official.npz').exists() for ep in {6,8,10,12,best_geo}):
        raise FileExistsError('Refusing to overwrite official results')
    official = [score_epoch(args.eval/f'epoch_{ep}', records, tokens) for ep in sorted({6,8,10,12,best_geo})]
    best = max(official, key=lambda x:x['health']['selected'])
    path = args.eval/f"epoch_{best['epoch']}"
    with np.load(path/'candidates.npz') as data, np.load(path/'official.npz') as scored:
        assert data['tokens'].tolist() == scored['tokens'].tolist() == tokens
        result, fold, idx = compare(dict(data), scored['metrics'], logs)
    assert abs(best['health']['selected']-result['default']['all']['PDMS']) < 1e-10
    np.savez(args.eval/'oof.npz', tokens=tokens, fold=fold, selected=idx)
    save(args.eval/'official_summary.json', dict(best_epoch=best['epoch'], geometry_best=best_geo,
         geometry=geometry, official=official, best=best, metric_index_sha256=sha(args.metric/'token_index.json'),
         workers=24, **result))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('config','work','eval','metric'):
        p.add_argument('--'+arg, required=True, type=Path)
    main(p.parse_args())
