"""Independent NumPy-only recheck of policy choices, denominators, staging and case sets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import gzip
import sys
import time
import numpy as np
from env.e2e.listwise_cache import atomic_json, digest, read

OUT=Path('eval_results/e2e/frozen64')
MODELS=['V4','V5-C']
eq=np.testing.assert_array_equal
I=np.arange(12146)


def check_replay(marker):
    spec=read(marker)
    assert marker.stem==spec['run_id'] and marker.parent.name==spec['split']
    part,=spec['parts']
    assert digest(part['path'])==part['sha256']
    with np.load(part['path']) as f:
        sel=f['selected']
        ix=np.arange(len(sel))
        assert len(sel)==part['frames']==spec['frames']==len(set(f['tokens']))
        if 'candidates' in f:
            eq(f['candidates'][ix,sel],f['prediction'])
        if spec['split']=='navtest':
            j=int(spec['model']=='v5c')
            k=list(policies['lambdas']).index(spec['definitions'].get('lam',0.))
            eq(f['tokens'],policies['tokens'])
            eq(f['logs'],policies['logs'])
            eq(sel,policies['selected'][j,:,k])
            eq(f['original_selected'],policies['selected'][j,:,0])
            for c,label in enumerate(policies['metrics']):
                eq(f['scene_'+label.lower()],policies['v2'][j,k,:,c])
        else:
            eq(f['y'][...,0],val['y'])
            eq(f['all_v1'][...,1],val['DAC'])
    return str(marker),digest(marker)


def verify(j,name):
    dest=OUT/name
    c=dict(np.load(dest/'candidate_metrics.npz'))
    data=dict(np.load(dest/'compatibility.npz'))
    eq(c['token'],policies['tokens'])
    eq(c['token'],data['token'])
    eq(data['selected'],policies['selected'][j])
    eq(data['lambdas'],policies['lambdas'])
    eq(c['candidate_idx'],np.arange(64))
    p=c['metrics'][...,6].astype(float)
    s=c['score'].astype(float)
    sel=c['baseline_selected']
    eq(data['selected'][:,0],sel)
    eq(c['S_rank'][I,sel],1)
    eq(c['safe'],(c['metrics'][...,[0,1,3,5]]==1).all(2))
    np.testing.assert_allclose(p.mean(),pool[name]['pdms']['mean'],rtol=0,atol=1e-12)
    for key,row in pool[name]['subsets'].items():
        label=key.rstrip('0123456789')
        k=int(key[len(label):])
        mask=c[label+'_rank']<=k
        eq(mask.sum(1),k)
        np.testing.assert_allclose(p[mask].reshape(len(I),k).max(1).mean(),row['oracle'],rtol=0,atol=1e-12)
    valid=data['previous']>=0
    assert valid.sum()==10040
    prev=data['previous'][valid]
    eq(c['log_name'][valid],c['log_name'][prev])
    dt=c['time_us'][valid]-c['time_us'][prev]
    assert (dt>0).all() and (dt<=550000).all()
    with gzip.open(dest/'selection_changes.csv.gz','rt') as stream:
        rows=csv.DictReader(stream)
        for k,lam in enumerate(data['lambdas']):
            flags=data['ec'][:,k]
            eq(flags[~valid],-1)
            assert np.isin(flags[valid],[0,1]).all()
            # A binary penalty can only move a winner to the best compatible alternative.
            best=np.where(flags==1,s,-np.inf).argmax(1)
            change=(flags[I,sel]==0)&(flags[I,best]==1)&((s[I,sel]-s[I,best])<lam*np.log(100.))
            idx=np.where(change,best,sel)
            eq(idx,data['selected'][:,k])
            v=policies['v2'][j,k]
            eq(np.nan_to_num(v[:,8],nan=-1),flags[I,idx])
            score=v[:,:4].prod(1)*(np.nan_to_num(v[:,4:9])@[5,5,2,2,2])/(14+2*valid)
            np.testing.assert_allclose(v[:,9],score,rtol=0,atol=1e-12)
            ref=inertia[name]['rows'][k]
            np.testing.assert_allclose(np.nanmean(v,0),[ref[label] for label in policies['metrics']],rtol=0,atol=1e-12)
            eq((v[:,9]==0).sum(),ref['zeros'])
            eq(change.sum(),ref['paired']['changed']['sum'])
            np.testing.assert_allclose(p[I,idx].mean(),ref['PDMS'],atol=3e-8,rtol=0)
            for i in I:
                row=next(rows)
                assert row['token']==c['token'][i] and float(row['lambda'])==lam
                assert int(row['new_selected'])==idx[i] and abs(float(row['EPDMS'])-score[i])<1e-12
        assert next(rows,None) is None
    fail=policies['v2'][j,0,:,8]==0
    no=fail&~(data['ec'][:,0]==1).any(1)
    eq(c['token'][no],cases['navtest'][name]['inertia']['no_compatible'])
    speed=np.linalg.norm(np.load('eval_results/e2e/navsim_depth_scorer/navtest_metadata.npz')['velocity'].astype(float),axis=1)
    out={}
    case=cases['navtest'][name]['inertia']
    case['recovered_via_history']={}
    for k,lam in enumerate(data['lambdas']):
        good=no&(policies['v2'][j,k,:,8]==1)
        prev=data['previous'][good]
        assert (data['selected'][prev,0]!=data['selected'][prev,k]).all()
        case['recovered_via_history'][str(lam)]=c['token'][good].tolist()
    for k,mask in {'lt5':speed<5,'5to10':(speed>=5)&(speed<10),'ge10':speed>=10}.items():
        out[k]=dict(pairs=int((valid&mask).sum()),fail=int((fail&mask).sum()),none=int((no&mask).sum()),
                    none_safe90=int((no&mask&(c['safe']&(p>=.90)).any(1)).sum()))
    return out


if __name__=='__main__':
    if '--wait' in sys.argv:
        for _ in range(720):
            if len(list((OUT/'replay').glob('*/*.json')))==21 and (OUT/'geometry.json').exists():
                break
            time.sleep(5)
    pool=read(OUT/'pool.json')
    inertia=read(OUT/'inertial.json')
    geo=read(OUT/'geometry.json')
    val=dict(np.load(OUT/'val.npz'))
    policies=dict(np.load(OUT/'policies.npz'))
    cases=dict(navtest=dict(pool_extremes=pool['extremes']),val=geo['val']['cases'])
    for n in MODELS:
        cases['navtest'][n]=dict(oracle_zero=pool[n]['oracle_zero_tokens'],geometry=geo[n]['cases'],
            low_R_bad=read(OUT/'competition.json')[n]['low']['tokens'],inertia=read(OUT/n/'inertial_cases.json'))
    summary=dict(bootstrap=dict(unit='log',n=10000,seed=0),models=MODELS,stages=['inertial','geometry','pool'],
                 inputs=digest(OUT/'manifest.json'),speed={})
    for j,n in enumerate(MODELS):
        summary['speed'][n]=verify(j,n)
        print('verified',n,summary['speed'][n])
    markers=sorted((OUT/'replay').glob('*/*.json'))
    assert len(markers)==21
    with ThreadPoolExecutor(4) as workers:
        summary['replay']=dict(workers.map(check_replay,markers))
    atomic_json(OUT/'cases.json',cases)
    summary['results']={p.name:digest(p) for p in OUT.glob('*.json') if p.name!='summary.json'}
    summary['details']={str(p.relative_to(OUT)):digest(p)
                        for pattern in ('*.npz','*.csv','*/*.npz','*/*.csv*','*/*.json')
                        for p in OUT.glob(pattern)}
    summary['code']={str(p):digest(p) for p in sorted(Path('env/e2e').glob('frozen64*.*'))}
    summary['checks']={'v2_rows':242920,'EC_pairs':200800,'original_pose_precision':'fp32','shards':len(markers)}
    for n in MODELS:
        summary[n]=dict(selected=pool['groups']['all']['selected']['v4' if n=='V4' else 'v5'],
                        mean=pool[n]['pdms']['mean'],inertial=inertia[n]['rows'],road=geo[n]['bad'])
    atomic_json(OUT/'summary.json',summary)
    print('All checks passed')
