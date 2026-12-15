"""Paired per-frame audit of an evaluated V5-A epoch and the V4 val-best EMA."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import pickle
import sqlite3
import zlib

import numpy as np
from env.e2e.listwise_cache import atomic_json, read, digest, METRICS


def bootstrap(diff, logs):
    names, idx = np.unique(logs, return_inverse=True)
    idx = idx.ravel()
    sample = np.random.default_rng(0).integers(len(names), size=(5000,len(names)))
    counts = np.bincount(idx)[sample].sum(1)
    sums = np.bincount(idx, weights=diff)[sample].sum(1)
    return np.quantile(sums/counts, [.025,.975]).tolist()


def deficits(m):
    factor = m[:,0]*m[:,1]
    losses = np.column_stack((1-factor, factor[:,None]*(1-m[:,2:5])*[5/12,5/12,2/12]))
    np.testing.assert_allclose(losses.sum(1), 1-m[:,6], atol=1e-6, rtol=0)
    return losses


def compare(a, b, logs):
    n = len(a)
    delta = a-b
    extra = (deficits(a)-deficits(b)).mean(0)*100
    za, zb = (x[:,6]==0 for x in (a,b))
    names = list(METRICS)+['ADE_m','FDE_m']
    fields = {key:dict(v5a=float(a[:,i].mean()), v4=float(b[:,i].mean()),
                       difference=float(delta[:,i].mean()), ci95=bootstrap(delta[:,i],logs))
              for i,key in enumerate(names)}
    return dict(n=n, logs=len(set(logs)), metrics=fields,
                extra_loss_pp=dict(zip(('NC_DAC','EP','TTC','Comfort'),extra.tolist())),
                zero=dict(v5a=int(za.sum()),v4=int(zb.sum()),both=int((za & zb).sum()),
                          new=int((za & ~zb).sum()),recovered=int((~za & zb).sum())),
                failures={k:dict(v5a=int((a[:,i]==0).sum()),v4=int((b[:,i]==0).sum()))
                          for i,k in enumerate(METRICS[:6])})


def main(config, epoch, out):
    cfg = read(config)
    train = Path(cfg['work_dir'])/'train'
    base = Path(read(cfg['v4_config'])['eval_dir'])
    assert read(base/'official_summary.json')['best_epoch']==8
    base = base/'epoch_8'
    source = read(base/'official.json')
    assert source['checkpoint_sha256']==cfg['v4_ema_sha256']
    assert digest(base/'official.npz')==source['sha256']
    assert digest(base/'candidates.npz')==source['candidates_sha256']
    val = train/f'val/epoch_{epoch}'
    row = read(train/'curve.json')[epoch-1]
    assert row['epoch']==epoch and row['scores_sha256']==digest(val/'scores.npz')
    rows = read(Path(cfg['manifests'])/'val_manifest.json')['records']
    tokens = np.array([r['token'] for r in rows])
    logs = np.array([r['log'] for r in rows])
    eq = np.testing.assert_array_equal
    n = len(rows)
    assert n==len(set(tokens))==18179 and len(set(logs))==214
    with np.load(base/'candidates.npz') as c, np.load(base/'official.npz') as b, np.load(val/'scores.npz') as a:
        for data in (a,b,c):
            eq(data['tokens'],tokens)
        for data in (a,b):
            eq(data['names'], METRICS)
        sel = (np.arange(n), c['selected'])
        v4 = b['metrics'][sel].astype(float)
        v5 = a['metrics'].astype(float)
        eq(v4[:,6],a['v4'])
        speed, lead = a['speed'], a['lead_x']
        eq(speed,np.linalg.norm(c['ego'][:,:2].astype(float),axis=1))
        xy4 = c['poses'][sel][...,:2].astype(float)
        check = c['ade'][sel]
    xy5 = np.empty_like(xy4)
    for i in range(4):
        with np.load(val/f'rank_{i}.npz') as part:
            eq(part['index'],np.arange(i,n,4))
            eq(part['tokens'],tokens[i::4])
            xy5[i::4]=part['poses'][...,:2]
    uri=Path(cfg['index']).resolve().as_uri()+'?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        targets={t:pickle.loads(zlib.decompress(d))[1][:,:2] for t,d in db.execute(
            "SELECT token,data FROM scenes WHERE split='val' ORDER BY rowid")}
    assert len(targets)==n
    gt=np.stack([targets[t] for t in tokens])
    def add_errors(metrics, xy):
        distance=np.linalg.norm(xy-gt,axis=-1)
        return np.column_stack((metrics,distance.mean(1),distance[:,-1]))
    a, b = add_errors(v5,xy5), add_errors(v4,xy4)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(b[:,7],check,atol=1.e-5,rtol=0)
    assert abs(a[:,6].mean()-row['val_score'])<1.e-12
    masks={'all':speed>=0,'speed_lt_0.5':speed<.5,'speed_0.5_5':(.5<=speed)&(speed<5),
           'speed_5_10':(5<=speed)&(speed<10),'speed_10_12':(10<=speed)&(speed<12),
           'speed_ge_12':speed>=12,'lead_gt_70':lead>70}
    stats={key:compare(a[mask],b[mask],logs[mask]) for key,mask in masks.items()}
    for key in row['slices']:
        assert stats[key]['n']==row['slices'][key]['n']
    out.mkdir(exist_ok=True,parents=True)
    path=out/f'epoch_{epoch}.npz'
    np.savez(path,tokens=tokens,logs=logs,speed=speed,lead_x=lead,v5a=a,v4=b,
             names=list(METRICS)+['ADE_m','FDE_m'])
    atomic_json(path.with_suffix('.json'),dict(split='val',epoch=epoch,v4_epoch=8,seed=0,draws=5000,
                source=digest(__file__),sha256=digest(path),v4_scores=source['sha256'],
                v5a_scores=row['scores_sha256'],slices=stats))
    for k,r in stats.items():
        print(k,r['n'],r['logs'],r['metrics']['PDMS'],r['zero'])
    print(stats['all'])


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with checks enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epoch',type=int,required=True)
    args=parser.parse_args()
    main(args.config,args.epoch,args.out)
