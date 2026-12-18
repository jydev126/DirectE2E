"""E2 v1.1 physical events on frozen poses. Join train labels separately, never infer them from knots."""
from collections import Counter
import gc
import hashlib
import lzma
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
import pandas as pd
import shapely as sh
from navsim.common.dataloader import MetricCacheLoader
from env.e2e import v3_road_dac as geom
from env.e2e.frozen64_common import (OUT, WORK, BASE, gated, np, eq, read, atomic_json,
                                     identity, digest, save)

VAL=BASE/'navsim_v4_kinematic/epoch_8'


def world(p,ego):
    a=ego.rear_axle.heading
    c,s=np.cos(a),np.sin(a)
    w=p.astype(float)
    w[...,:2]=w[...,:2]@np.array([[c,s],[-s,c]])+ego.rear_axle.serialize()[:2]
    w[...,2]+=a
    return w


def events(prefix,coords,bad,times):
    n=len(bad)
    present=bad.any((1,2))
    step,corner=np.divmod(bad.reshape(n,-1).argmax(1),4)
    xy=coords[np.arange(n),step,corner]
    return {prefix:~present,prefix+'_t':np.where(present,times[step],np.nan),
            prefix+'_x':np.where(present,xy[:,0],np.nan),prefix+'_y':np.where(present,xy[:,1],np.nan)}


def inspect(i,probe=False):
    rec=records[i]
    blob=Path(rec['path']).read_bytes()
    sha=hashlib.sha256(blob).hexdigest()
    if 'sha256' in rec:
        assert sha==rec['sha256']
    cache=pickle.loads(lzma.decompress(blob))
    ego=cache.ego_state
    area=cache.drivable_area_map
    use=area.get_indices_of_map_type(geom.LAYERS)
    polys=[area._geometries[k] for k in use]
    assert len(polys)
    js,ks=np.where(pop[:,i])
    p=np.stack([poses[j][i,k] for j,k in zip(js,ks)])
    def arr(tr):
        return geom.get_trajectory_as_array(tr,geom.SAMPLING,ego.time_point)
    ref=arr(cache.trajectory)
    raw=np.stack([arr(geom.transform_trajectory(geom.Trajectory(poses=x),ego)) for x in p])
    sim=geom.PDMSimulator(geom.SAMPLING).simulate_proposals(np.concatenate([ref[None],raw]),ego)[1:]
    wc=geom.corners(world(p,ego))
    coords=np.concatenate([wc,geom.corners(raw),geom.corners(sim)],axis=1)
    # Query each allowed polygon with exactly the official strict contains predicate.
    tree=sh.STRtree(polys)
    points=sh.points(coords.reshape(-1,2))
    bad=np.ones(len(points),bool)
    bad[tree.query(points,predicate='within')[0]]=False
    bad=bad.reshape(coords.shape[:-1])
    if probe or i%500==0:
        eq(bad,~area.points_in_polygons(coords)[use].any(0))
    sel=chosen[js,i]
    rows=dict(frame=i,token=rec['token'],log_name=rec['log'],time_us=ego.time_point.time_us,
              model=js,candidate_idx=ks,baseline_selected=sel,selected=ks==sel,R=road[js,i,ks],
              DAC=dac[js,i,ks],polygons=len(use))
    for label,s,t,times in [('knot',0,8,np.arange(1,9)*.5),('open',8,49,np.arange(41)*.1),
                             ('tracked',49,90,np.arange(41)*.1)]:
        rows.update(events(label,coords[:,s:t],bad[:,s:t],times))
    if test:
        assert rows['time_us']==b['time_us'][i]
    else:
        rows['y']=y[i,ks]
    return pd.DataFrame(rows),sha


def task(args):
    j,idx=args
    path=dest/f'{j:04d}.csv'
    done=path.with_suffix('.json')
    if done.exists():
        data=read(done)
        assert digest(path)==data['sha256'] and data['binding']==binding
        return len(idx)
    out,hashes=zip(*(inspect(i) for i in idx))
    pd.concat(out).to_csv(path,index=False)
    atomic_json(done,dict(sha256=digest(path),binding=binding,cache=list(hashes)))
    return len(idx)


def load():
    global records,poses,pop,road,dac,chosen,y,b
    if test:
        ds,b=gated()
        paths=MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
        records=[dict(token=t,path=str(paths[t]),log=log) for t,log in zip(b['tokens'],b['logs'])]
        poses=[d['poses'] for d in ds]
        road=np.stack([d['R'] for d in ds])
        dac=np.stack([d['good'] for d in ds])
        chosen=np.stack([d['sel'] for d in ds])
        pop=(~dac)|(np.arange(64)==chosen[...,None])
    else:
        z=dict(np.load(OUT/'val.npz'))
        cfg=read('configs/e2e/navsim_v4_kinematic.json')
        records=[r for r in read(cfg['metric_index'])['records'] if r['split']=='val']
        by={r['token']:r for r in records}
        records=[by[t] for t in z['token']]
        eq([r['log'] for r in records],z['log_name'])
        with np.load(VAL/'candidates.npz') as c:
            eq(c['tokens'],z['token'])
            poses=[c['poses']]
        y=z['y']
        road,dac,chosen=[z[k][None] for k in ['R','DAC','baseline_selected']]
        pop=(~dac)|(~y[None])|(np.arange(64)==chosen[...,None])


if __name__=='__main__':
    geom.no_device()
    test=sys.argv[1]=='test'
    split='navtest' if test else 'val'
    dest=WORK/('geometry_'+split)
    dest.mkdir(exist_ok=True)
    start=time.time()
    load()
    binding=identity([digest(__file__),digest(OUT/('manifest.json' if test else 'val.json'))])
    trial=inspect(pop.sum((0,2)).argmax(),True)[0]
    eq(trial.tracked,trial.DAC)
    print(split,'probe',len(trial),'population',pop.sum(),time.time()-start)
    gc.collect()
    gc.freeze()
    tasks=list(enumerate(np.array_split(np.arange(len(records)),400)))
    n=0
    with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
        for i,k in enumerate(pool.imap_unordered(task,tasks)):
            n+=k
            if i%20==0:
                print(split,n,round(time.time()-start))
    df=pd.concat([pd.read_csv(dest/f'{j:04d}.csv',dtype={'token':str},float_precision='round_trip') for j,_ in tasks])
    eq(df.tracked,df.DAC)
    eq(np.stack([df.model,df.frame,df.candidate_idx],1)[np.lexsort((df.candidate_idx,df.frame,df.model))],
       np.stack(np.where(pop),1))
    if test:
        hashes=sum([read(dest/f'{j:04d}.json')['cache'] for j,_ in tasks],[])
        actual=identity([dict(token=r['token'],path=r['path'],sha256=h) for r,h in zip(records,hashes)])
        assert actual==read(OUT/'manifest.json')['V4']['v1_binding']['cache']
    df['run_id']=np.where(df.model==0,'V4','V5-C')
    df['split']=split
    df['protocol']='v1.1'
    df.to_csv(OUT/('events_'+split+'.csv'),index=False)
    print('passed',len(df),time.time()-start)
