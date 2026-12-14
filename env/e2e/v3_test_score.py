"""Stream one all64 and two independent top-1 evaluations per token from a locked export."""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from env.e2e.listwise_cache import read, digest, atomic_json, METRICS
from env.e2e.navsim_scorer_experiments import _official_one, FIELDS
from env.navsim.eval_all64_pdms import _score_token_all64

MODES = ('selected', 'adapted')


def evaluate(job):
    token, path, poses, choices = job
    key, table = _score_token_all64((token, path, poses))
    assert key == token and table.shape == (64, 7)
    singles = []
    for choice in choices:
        row = _official_one((token, path, poses[choice]))
        assert row['token'] == token and row['valid']
        singles.append([row[k] for k in FIELDS])
    return table, np.array(singles, dtype='d')


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def main(args):
    from navsim.common.dataloader import MetricCacheLoader
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    root = args.out
    lock = read(root/'frozen.json')
    assert lock['sha256'] == args.sha and digest(args.meta)==lock['metadata_sha256']
    assert lock['default']==dict(w_im=.1,w_prog=0.,alpha_col=1.5,alpha_hw=.5,w_jerk=.02)
    assert lock['adapted']==dict(lock['default'],w_im=.05,w_prog=.15)
    caches = MetricCacheLoader(args.cache).metric_cache_paths
    meta = load(args.meta)
    assert len(caches)==len(meta['tokens'])==12146 and set(meta['tokens'])==set(caches)
    blocks = root/'scores'
    blocks.mkdir(exist_ok=True)
    started = time.time()
    jobs = {f'rank_{rank}_{block:03d}' for rank in range(4) for block in range(19)}
    seen, total = set(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while jobs:
            ready = sorted(k for k in jobs if (root/(k+'.npz')).exists())
            if not ready:
                if time.time()-started>7200:
                    raise TimeoutError('Export incomplete')
                time.sleep(3)
                continue
            for key in ready:
                path = root/(key+'.npz')
                part = load(path)
                ids = part['index']
                assert set(ids).isdisjoint(seen) and len(set(ids))==len(ids)
                seen.update(ids)
                np.testing.assert_array_equal(part['tokens'], meta['tokens'][ids])
                np.testing.assert_array_equal(part['log_names'], meta['log_names'][ids])
                for mode,params in zip(MODES,('default','adapted')):
                    spec = lock[params]
                    score = part['fixed']+spec['w_im']*part['log_im']+spec['w_prog']*part['progress']
                    np.testing.assert_array_equal(part[mode],score.argmax(1))
                links = [Path(caches[t]) for t in part['tokens']]
                for f,t,l in zip(links,part['tokens'],part['log_names']):
                    assert f.parent.name==t and f.parents[2].name==l
                dst = blocks/path.name
                if not dst.exists():
                    work = [(str(t),str(f),p,(i,j)) for t,f,p,i,j in zip(
                        part['tokens'],links,part['poses64'],part['selected'],part['adapted'],strict=True)]
                    score_rows = list(pool.map(evaluate,work,chunksize=2))
                    table,single = map(np.stack,zip(*score_rows))
                    with dst.with_suffix('.partial').open('wb') as fp:
                        np.savez(fp,index=ids,metrics=table,top1=single,export_hash=digest(path))
                    dst.with_suffix('.partial').rename(dst)
                scored = load(dst)
                assert scored['export_hash'].item()==digest(path)
                np.testing.assert_array_equal(scored['index'],ids)
                table,single = scored['metrics'],scored['top1']
                error = np.abs(single-table[np.arange(len(ids))[:,None],np.column_stack([part[k] for k in MODES])])
                assert np.isfinite(table).all() and np.isfinite(single).all() and error.max()<1e-6, (key,error.max())
                total += len(ids)
                jobs.remove(key)
                print(key,total,'max_error',error.max(),'elapsed',time.time()-started,flush=True)
    assert seen==set(range(12146))
    while not all((root/f'done_{r}.json').exists() for r in range(4)):
        if time.time()-started > 7200:
            raise TimeoutError('Missing export completion')
        time.sleep(2)
    parts = []
    for path in sorted(root.glob('rank_*.npz')):
        x = load(path)
        z = load(blocks/path.name)
        x.update(metrics=z['metrics'],top1=z['top1'])
        parts.append(x)
    order = np.concatenate([p['index'] for p in parts]).argsort()
    v = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(v['index'],np.arange(12146))
    np.testing.assert_array_equal(v['tokens'],meta['tokens'])
    np.testing.assert_array_equal(v['log_names'],meta['log_names'])
    assert len(set(v['log_names']))==136
    rows = np.arange(len(order))
    errors = {}
    for i,k in enumerate(MODES):
        name = ('default','adapted')[i]
        pred = v['top1'][:,i]
        e = np.abs(pred-v['metrics'][rows,v[k]])
        assert e.max()<1e-6
        errors[name]=dict(zip(METRICS,e.max(0).tolist()))
        with (root/(name+'.csv')).open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['token','log_name','index',*FIELDS])
            for tok,log,sel,values in zip(v['tokens'],v['log_names'],v[k],pred,strict=True):
                w.writerow([tok,log,sel,*values])
    np.savez(root/'v3_all64.npz',**v,names=METRICS,modes=['default','adapted'])
    atomic_json(root/'verified.json',dict(frames=len(order),logs=136,all64_sha256=digest(root/'v3_all64.npz'),
                max_errors=errors,lock_sha256=digest(root/'frozen.json'),workers=args.workers,
                seconds=time.time()-started,code={f:digest(f) for f in (__file__,'env/navsim/eval_all64_pdms.py',
                'env/e2e/navsim_scorer_experiments.py')}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('out','meta','cache'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--sha',required=True)
    parser.add_argument('--workers',type=int,default=24)
    main(parser.parse_args())
