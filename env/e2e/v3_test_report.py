"""Paired statistics only. All selections come from the frozen input files."""
import argparse
import csv
from pathlib import Path
import numpy as np
from env.e2e.listwise_cache import METRICS, atomic_json, digest, read


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def stats(metrics, ade, mask):
    return dict(n=int(mask.sum()),ADE_m=float(ade[mask].mean()),
                **dict(zip(METRICS,metrics[mask].mean(0).tolist())))


def paired(values,logs):
    names,grp=np.unique(logs,return_inverse=True)
    num=np.bincount(grp,weights=values)
    den=np.bincount(grp)
    picks=np.random.default_rng(0).integers(len(names),size=(5000,len(names)))
    diffs=num[picks].sum(1)/den[picks].sum(1)
    return dict(logs=len(names),n=len(values),delta=float(values.mean()),
                ci95=np.quantile(diffs,[.025,.975]).tolist())


def health(m):
    return dict(candidates=int(m.shape[0]*m.shape[1]),mean_PDMS=float(m[...,6].mean(dtype='d')),
                oracle=float(m[...,6].max(1).mean(dtype='d')),
                zero_count={METRICS[j]:int((m[...,j]==0).sum()) for j in (6,1,0,3)},
                zero_rate={METRICS[j]:float((m[...,j]==0).mean()) for j in (6,1,0,3)})


def main(a):
    root=a.out
    lock=read(root/'frozen.json')
    verified=read(root/'verified.json')
    assert verified['lock_sha256']==digest(root/'frozen.json')
    assert verified['all64_sha256']==digest(root/'v3_all64.npz')
    for i in range(4):
        rank=read(root/f'device_{i}.json')
        end=read(root/f'done_{i}.json')
        assert rank['physical']==i+4 and rank['physical_guard'] and rank['deterministic'] and all(rank['tf32'])
        assert set(rank['nodes']+end['nodes'])=={f'/dev/alixpu_ppu{j}' for j in range(4,8)}
        assert end['frames']==len(range(i,12146,4))
    old=read(a.listwise/'delivery.json')
    assert read(a.listwise/'delivery_audit.json')['passed']
    for file in (a.meta,a.depth,a.base):
        assert old['reference_sha256'][str(file)]==digest(file)
    v=load(root/'v3_all64.npz')
    depth,base,meta,choices=map(load,[a.depth,a.base,a.meta,a.listwise/'choices.npz'])
    eq=np.testing.assert_array_equal
    eq(v['names'],METRICS)
    eq(v['modes'],['default','adapted'])
    tokens,logs=v['tokens'],v['log_names']
    assert len(tokens)==len(set(tokens))==12146 and len(set(logs))==136
    rows=np.arange(len(tokens))
    for ref in depth,base,meta,choices:
        eq(tokens,ref['tokens'])
    eq(rows,v['index'])
    eq(rows,choices['indices'])
    eq(logs,meta['log_names'])
    eq(logs,choices['log_names'])
    eq(v['ego_status'],choices['ego_status'])
    eq(v['ego_status'][:,:2],meta['velocity'].astype('f'))
    eq(choices['score'].argmax(-1),choices['selected'])
    assert v['poses64'].shape==(12146,64,8,3) and v['z_safe'].shape==(12146,64,3)
    assert v['metrics'].shape==(12146,64,7) and v['top1'].shape==(12146,2,7)
    for field in ('poses64','z_safe','z_im','fixed','log_im','progress','score','adapted_score','metrics','top1'):
        assert np.isfinite(v[field]).all()
    speed=np.linalg.norm(v['ego_status'][:,:2].astype('d'),axis=1)
    masks={'all':speed>=0,'<0.5':speed<.5,'0.5-5':(speed>=.5)&(speed<5),
           '5-10':(speed>=5)&(speed<10),'>=10':speed>=10}
    assert sum(int(m.sum()) for m in list(masks.values())[1:])==len(rows)
    methods={'default':(v,v['selected']),'adapted':(v,v['adapted']),
             'depth':(depth,depth['selected']),'depth_ddc0_imi003':(depth,choices['native_alternative']),
             'listwise_v1':(depth,choices['selected']),'base':(base,base['selected'])}
    scores,ades={},{}
    for name,(data,idx) in methods.items():
        assert idx.shape==(len(tokens),) and idx.min()>=0 and idx.max()<64
        scores[name]=data['metrics'][rows,idx].astype('d')
        xy=data['poses64'][rows,idx,:,:2].astype('d')
        ades[name]=np.linalg.norm(xy-meta['target'][...,:2].astype('d'),axis=2).mean(1)
        assert np.isfinite(ades[name]).all()
    checks={}
    for j,name in enumerate(('default','adapted')):
        params=lock[name]
        idx=methods[name][1]
        score=v['fixed']+params['w_im']*v['log_im']+params['w_prog']*v['progress']
        eq(idx,score.argmax(1))
        eq(idx,v['score' if j==0 else 'adapted_score'].argmax(1))
        with (root/(name+'.csv')).open() as f:
            data=list(csv.reader(f))[1:]
        eq(tokens,[r[0] for r in data])
        eq(logs,[r[1] for r in data])
        eq(idx,[int(r[2]) for r in data])
        eq(v['top1'][:,j],np.array([r[3:] for r in data],dtype='d'))
        checks[name]=float(np.abs(v['top1'][:,j]-scores[name]).max())
        assert checks[name]<1e-6
        scores[name]=v['top1'][:,j]
    with (a.listwise/'official/navtest.csv').open() as f:
        baseline=list(csv.DictReader(f))
    assert baseline[-1]['token']=='average' and all(r['valid']=='True' for r in baseline)
    eq(tokens,[r['token'] for r in baseline[:-1]])
    previous=np.array([float(r['score']) for r in baseline[:-1]])
    assert np.max(np.abs(scores['listwise_v1'][:,6]-previous))<1e-6
    scores['listwise_v1'][:,6]=previous
    for name,anchor in zip(('depth','depth_ddc0_imi003','listwise_v1','base'),
                           (.881682,.883501,.887721,.884120)):
        assert abs(scores[name][:,6].mean()-anchor)<1e-6
    slices={}
    for label,mask in masks.items():
        slices[label]=dict(frames=int(mask.sum()),logs=len(set(logs[mask])),
            models={k:stats(vals,ades[k],mask) for k,vals in scores.items()},
            health={k:health(vv['metrics'][mask]) for k,vv in [('v3',v),('depth',depth)]})
    comparisons={}
    for k in ('default','adapted'):
        comparisons[k]={ref:paired(scores[k][:,6]-scores[ref][:,6],logs)
                        for ref in ('depth','depth_ddc0_imi003','listwise_v1','base')}
    changed=int((v['selected']!=v['adapted']).sum())
    np.savez(root/'paired.npz',tokens=tokens,log_names=logs,speed=speed,methods=list(scores),
             selected=np.stack([idx for _,idx in methods.values()]),names=METRICS,
             metrics=np.stack(list(scores.values())),ade_m=np.stack(list(ades.values())))
    summary=dict(lock=lock,coverage=dict(tokens=len(tokens),logs=len(set(logs)),candidates=len(tokens)*64,
            independent_pdm_calls=2*len(tokens)),changed=changed,official_max_abs_error=checks,
            slices=slices,paired=comparisons,adapted_minus_default=paired(scores['adapted'][:,6]-scores['default'][:,6],logs),
            pairing='same tokens/logs only across generators; native depth, DDC0 and Listwise v1 share depth candidates',
            bootstrap='seed 0, 5000 paired log draws with replacement, frame-weighted mean, percentile 95% CI',
            evidence={str(f):digest(f) for f in (a.meta,a.depth,a.base,a.listwise/'choices.npz',
                        a.listwise/'official/navtest.csv',__file__,root/'v3_all64.npz',root/'paired.npz',
                        root/'default.csv',root/'adapted.csv',root/'verified.json')})
    atomic_json(root/'delivery.json',summary)
    print('complete',summary['coverage'],checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('out','meta','depth','base','listwise'):
        parser.add_argument('--'+key,required=True,type=Path)
    main(parser.parse_args())
