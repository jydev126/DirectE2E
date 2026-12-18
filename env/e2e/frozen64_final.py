"""Rebuild all official EC pairs for each policy and export paired comparisons."""
import gc
import sys
import time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from env.e2e import navsim_epdms as e
from env.e2e.frozen64_common import (a, N, I, OUT, WORK, eq, gated, names, lams, np, read,
                                    digest, save, atomic_json, bootstrap)

K=len(lams)


def join(log):
    path=WORK/'logs'/(log+'.npz')
    m=read(path.with_suffix('.json'))
    assert m['binding']==proof['binding'] and m['sha256']==digest(path)
    with np.load(path) as f:
        idx,states,ids,flags=f['idx'],f['states'],f['ids'],f['ec']
        eq(b['logs'][idx],log)
        assert not seen[idx].any()
        seen[idx]=True
        calls=f['calls']
        expected=set()
        for j,d in enumerate(ds):
            winners=d['sel'][idx]
            eq(ids[:,j,0],winners)
            eq(states[np.arange(len(idx)),j,winners],b['states'][j,idx])
            for n,r in enumerate(ids[:,j]):
                expected.update((n,j,int(x)) for x in set(r) if x!=winners[n])
            for k in range(K):
                col=j*K+k
                a.all_states[col,idx]=states[np.arange(len(idx)),j,ids[:,j,k]]
                a.all_raw[col,idx]=b['raw'][j,idx]
        assert expected==set(map(tuple,calls)) and len(calls)==len(expected)
        for (n,j,s),value in zip(calls,f['values'],strict=True):
            a.all_raw[j*K+np.flatnonzero(ids[n,j]==s),idx[n]]=value
        choices[:,idx]=ids.transpose(1,0,2)
        online[:,idx]=flags.transpose(1,0,2,3)
    return m


def full(j):
    v=a.finalize(j)
    m,k=divmod(j,K)
    ec=online[m,I,k,choices[m,:,k]]
    eq(np.nan_to_num(v[:,8],nan=-1),ec)
    print('verified',names[m],lams[k],np.nanmean(v,0))
    return v


def describe(x):
    return dict(n=len(x),q=np.percentile(x,[5,10,25,50,75,90,95]).tolist(),mean=float(x.mean()))


def analyze(j):
    d=ds[j]
    s=d['score'].astype(float)
    sel=d['sel']
    chosen=choices[j]
    v0=b['v2'][j]
    m=d['metrics']
    p=m[...,6]
    safe=(m[...,[0,1,3,5]]==1).all(2)
    fail=v0[:,8]==0
    comp=online[j,:,0]==1
    has=fail&comp.any(1)
    gap=s.max(1)-np.where(comp,s,-np.inf).max(1)
    result=dict(fail=int(fail.sum()),compatible=int(has.sum()),
                high=int((fail&(comp&(p>=.9)).any(1)).sum()),
                safe=int((fail&(comp&safe).any(1)).sum()),
                safe_high=int((fail&(comp&safe&(p>=.9)).any(1)).sum()),
                cost=describe(gap[has]),top2=describe(s.max(1)-np.partition(s,-2,axis=1)[:,-2]),
                all_gaps=describe((s.max(1)[:,None]-s).ravel()),rows=[])
    dest=OUT/d['name']
    frames=[]
    cases=dict(no_compatible=b['tokens'][fail&~has].tolist())
    save(dest/'compatibility.npz',token=b['tokens'],lambdas=lams,ec=online[j],selected=chosen,
         candidate_idx=np.arange(64),previous=b['previous'])
    for k,lam in enumerate(lams):
        v=values[j*K+k]
        idx=chosen[:,k]
        ch=idx!=sel
        pdms=np.where(ch,p[I,idx],d['ref'])
        ec=online[j,I,k,idx]
        old=online[j,I,k,sel]
        assert ((ec[ch]==1)&(old[ch]==0)).all()
        assert (idx[b['previous']<0]==sel[b['previous']<0]).all()
        assert not k or (s[I,sel]-s[I,idx]<=-lam*np.log(.01)+1e-12).all()
        win=(v[:,8]==1)&fail
        loss=(v[:,8]==0)&(v0[:,8]==1)
        rescued=(v0[:,-1]==0)&(v[:,-1]>0)
        new=(v0[:,-1]>0)&(v[:,-1]==0)
        reasons=np.select([ch,ec<0,ec==1,~(online[j,:,k]==1).any(1)],
                          ['EC','no_previous','already_ok','no_compatible'],'cost_or_tie')
        x=dict(token=b['tokens'],log_name=b['logs'],time_us=b['time_us'],
               previous_token=np.where(b['previous']>=0,b['tokens'][b['previous']],''),
               baseline_selected=sel,new_selected=idx,original_score=s[I,sel],model_score=s[I,idx],
               reranked_score=s[I,idx]+lam*np.log(np.where(ec==0,.01,1.)),EC_before_choice=old,
               EC_online=ec,reason=reasons,n_compatible=(online[j,:,k]==1).sum(1),
               changed=ch,score_loss=s[I,sel]-s[I,idx],saved=rescued,new_zero=new,
               repaired=win,regressed=loss,PDMS=pdms,delta_PDMS=pdms-d['ref'])
        delta=dict(PDMS=x['delta_PDMS'])
        for col,key in enumerate(e.SHORT):
            x[key]=v[:,col]
            delta[key]=x['delta_'+key]=v[:,col]-v0[:,col]
        fr=pd.DataFrame(dict(run_id=d['name'],split='navtest',protocol='v2+v1.1',method='inertial',**x))
        fr['lambda']=lam
        frames.append(fr)
        indicators={key:x[key] for key in ['changed','saved','new_zero','repaired','regressed','score_loss']}
        for h,label in enumerate(['NC','DAC']):
            indicators['new_'+label]=(v[:,h]<1)&(v0[:,h]==1)
            indicators['saved_'+label]=(v[:,h]==1)&(v0[:,h]<1)
        row=dict(lam=lam,penalty=float(-lam*np.log(.01)),PDMS=float(pdms.mean()),
                 zeros=int((v[:,-1]==0).sum()),v1_zeros=int((pdms==0).sum()),
                 **dict(zip(e.SHORT,np.nanmean(v,0).tolist())),
                 paired={key:boot(val) for key,val in {**delta,**indicators}.items()},
                 loss_per_change=float(x['score_loss'][ch].mean()) if ch.any() else 0.,
                 affordable=int((has&(gap<-lam*np.log(.01))).sum()),
                 v1_v2_DAC_difference=int((m[I,idx,1]!=v[:,1]).sum()))
        result['rows'].append(row)
        cases[str(lam)]={label:b['tokens'][mask].tolist() for label,mask in {
            'improve':win&(v[:,-1]>v0[:,-1])&~indicators['new_NC']&~indicators['new_DAC'],
            'collision':win&indicators['new_NC'],'offroad':win&indicators['new_DAC']}.items()}
    pd.concat(frames).to_csv(dest/'selection_changes.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
    atomic_json(dest/'inertial_cases.json',cases)
    return result


if __name__=='__main__':
    a.e=e
    a.cfg=e.official_config()
    a.K=K
    ds,b=gated()
    if '--wait' in sys.argv:
        print('Loaded frozen inputs, waiting for verified shards')
        for attempt in range(720):
            if (OUT/'tracked.json').exists():
                break
            time.sleep(5)
    proof=read(OUT/'tracked.json')
    assert proof['binding']==read(OUT/'probe.json')['binding']
    a.models=ds
    a.all_times=b['time_us']
    a.all_states=np.empty((2*K,N,41,11))
    a.all_raw=np.empty((2*K,N,19))
    choices=np.empty((2,N,K),int)
    online=np.empty((2,N,K,64),'i1')
    seen=np.zeros(N,bool)
    with ThreadPoolExecutor(10) as pool:
        meta=list(pool.map(join,np.unique(b['logs'])))
    assert seen.all() and sum(m['calls'] for m in meta)==proof['calls']
    print('Joined',proof)
    gc.collect()
    gc.freeze()
    with mp.get_context('fork').Pool(16) as pool:
        values=np.stack(pool.map(full,range(2*K)))
    save(OUT/'policies.npz',tokens=b['tokens'],logs=b['logs'],selected=choices,v2=values.reshape(2,K,N,10),
         lambdas=lams,metrics=e.SHORT)
    boot=bootstrap(b['logs'])
    result={name:analyze(j) for j,name in enumerate(names)}
    result.update(max_state_error=max(m['error'] for m in meta),
                  interaction=[{key:boot((values[K+k,:,i]-values[K,:,i])-(values[k,:,i]-values[0,:,i]))
                                for i,key in enumerate(e.SHORT)} for k in range(K)])
    atomic_json(OUT/'inertial.json',result)
