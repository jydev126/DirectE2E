"""E1. Log-level checkpoints. Only the causal function has access to ranking."""
import gc
import hashlib
import lzma
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
from env.e2e import navsim_epdms as e
from env.e2e.frozen64_common import (OUT, WORK, a, eq, gated, lams, np, read, save, digest, atomic_json, identity)


def causal(scores, original, states, previous, dt):
    """Parallel lambda axis. Never consult an outcome or another policy's choice."""
    s = scores.astype(float)
    if previous is None:
        return np.full(len(lams),original),np.full((len(lams),64),-1,'i1')
    k=round(dt/.1)
    assert 0<dt<.55 and k>0
    prev_states,choices=previous
    cur=states[:,:-k]
    time_s=np.arange(cur.shape[1])*.1
    memo={}
    for j in np.unique(choices):
        prior=np.broadcast_to(prev_states[j,k:],cur.shape)
        memo[j]=ego_is_two_frame_extended_comfort(cur,prior,time_s)
    flags=np.stack([memo[j] for j in choices])
    reranked=s+lams[:,None]*np.log(.99*flags+.01)
    sel=reranked.argmax(1)
    sel[reranked[:,original]==reranked.max(1)]=original
    assert sel[0]==original
    return sel,flags.astype('i1')


def frame(i,sim,probe=False):
    t=b['tokens'][i]
    rec=records[t]
    buf=Path(rec['path']).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==rec['sha256']
    blob=lzma.decompress(buf)
    cache=pickle.loads(blob)
    assert cache.file_path.parent.name==t and cache.log_name==b['logs'][i]
    assert cache.timepoint.time_us==b['time_us'][i] and cache.scene_type==e.SceneFrameType.ORIGINAL
    ego=cache.ego_state
    def array(tr):
        return get_trajectory_as_array(tr,sim.proposal_sampling,ego.time_point)
    ref=array(cache.trajectory)
    states=[]
    error=0.
    for j,d in enumerate(ds):
        arr=np.stack([ref]+[array(transform_trajectory(e.Trajectory(poses=p),ego)) for p in d['poses'][i]])
        tr=sim.simulate_proposals(arr,ego)[1:]
        win=d['sel'][i]
        assert tr.shape==(64,41,11) and np.isfinite(tr).all()
        error=max(error,float(abs(tr[win]-b['states'][j,i]).max()))
        if probe:
            for idx in {0,31,63,win}:
                two=sim.simulate_proposals(arr[[0,idx+1]],ego)[1]
                error=max(error,float(abs(tr[idx]-two).max()))
        assert error<=1e-9,(t,error)
        tr[win]=b['states'][j,i]
        states.append(tr)
    return blob,np.stack(states),error


def score(blob,pose,sim,scorer,traffic,ref):
    row,state=e.pdm_score(pickle.loads(blob),e.Trajectory(poses=pose),sim.proposal_sampling,sim,scorer,traffic)
    np.testing.assert_allclose(ref,state,atol=1e-9,rtol=0)
    values=np.hstack([row[k].iloc[0] for k in e.RAW])
    eq(values[14:],[5,5,2,2,2])
    assert np.isfinite(values).all()
    return values


def engines():
    sim=e.instantiate(cfg.simulator)
    scorer=e.instantiate(cfg.scorer)
    return sim,scorer,e.instantiate(cfg.traffic_agents_policy.non_reactive,sim.proposal_sampling)


def run(log):
    path=WORK/'logs'/(log+'.npz')
    done=path.with_suffix('.json')
    if done.exists():
        meta=read(done)
        assert meta['binding']==binding and digest(path)==meta['sha256']
        return meta
    e.cpu_only()
    systems=engines()
    idx=np.flatnonzero(b['logs']==log)
    idx=idx[np.argsort(b['time_us'][idx])]
    states=np.empty((len(idx),2,64,41,11))
    ids=np.empty((len(idx),2,len(lams)),'u1')
    ec=np.empty((*ids.shape,64),'i1')
    calls=[]
    raw=[]
    errors=[]
    seen={}
    for n,i in enumerate(idx):
        blob,states[n],err=frame(i,systems[0])
        errors.append(err)
        p=b['previous'][i]
        dt=(b['time_us'][i]-b['time_us'][p])*1e-6
        for j,d in enumerate(ds):
            prev=None if p<0 else (states[seen[p],j],ids[seen[p],j])
            win=d['sel'][i]
            ids[n,j],ec[n,j]=causal(d['score'][i],win,states[n,j],prev,dt)
            assert p<0 or ec[n,j,0,win]==b['v2'][j,i,8]
        seen[i]=n
        # Choices are frozen before any traffic scoring. Deduplicate across policies.
        for j,d in enumerate(ds):
            for k in np.unique(ids[n,j]):
                if k!=d['sel'][i]:
                    calls.append((n,j,k))
                    raw.append(score(blob,d['poses'][i,k],*systems,states[n,j,k]))
    e.cpu_only()
    save(path,idx=idx,states=states,ids=ids,ec=ec,calls=np.array(calls,dtype=int).reshape(-1,3),
         values=np.array(raw).reshape(-1,19))
    meta=dict(binding=binding,n=len(idx),calls=len(calls),error=max(errors),sha256=digest(path))
    atomic_json(done,meta)
    return meta


if __name__=='__main__':
    start=time.time()
    cfg=e.official_config()
    plan=read(a.CACHE/'plan.json')
    records={}
    for tokens in [plan['probe'],*plan['blocks']]:
        records.update(read(a.CACHE/'blocks'/(tokens[0]+'.json'))['records'])
    ds,b=gated()
    proof=read(OUT/'manifest.json')
    assert identity(records)==proof['cache_v2']['files_sha256']
    binding=identity([proof,digest(__file__),lams.tolist()])
    systems=engines()
    errors=[]
    for i in [*np.flatnonzero(np.isin(b['tokens'],plan['probe'])),1234,6000,10000]:
        blob,tr,err=frame(i,systems[0],True)
        errors.append(err)
        for j,d in enumerate(ds):
            win=d['sel'][i]
            x=score(blob,d['poses'][i,win],*systems,tr[j,win])
            np.testing.assert_allclose(x,b['raw'][j,i],atol=1e-12,rtol=0)
    print('Batch and official 2-row probe passed',errors)
    atomic_json(OUT/'probe.json',dict(binding=binding,errors=errors))
    gc.collect()
    gc.freeze()
    logs,counts=np.unique(b['logs'],return_counts=True)
    n=calls=0
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        for j,m in enumerate(pool.imap_unordered(run,logs[np.argsort(-counts)])):
            n+=m['n']
            calls+=m['calls']
            print(j+1,n,calls,round(time.time()-start,1))
    assert n==len(b['tokens'])
    atomic_json(OUT/'tracked.json',dict(binding=binding,n=n,calls=calls))
