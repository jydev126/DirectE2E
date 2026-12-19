"""History-only initialization for the V4 Ep8 navtest steering ablation."""
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from env.evaluation.research_scene import sensor_log, relative
from env.evaluation.research_query import connect

ROOT = Path('eval_results/e2e/navsim_v4_kinematic/tracking_all')
SNAPSHOT = '450932cd103f0db6f8eba4769f51ff913de5efc8e3255da062ef3fffa045177f'
BASE = 3.089
samples = {}


def estimate(prev, now, dt, vx):
    delta = now - prev
    dh = (delta[2]+np.pi) % (2*np.pi)-np.pi
    chord = np.linalg.norm(delta[:2])
    speed = chord/dt
    usable = .4 <= dt <= .6 and speed >= 1 and vx >= 1
    curvature = 2*np.sin(dh/2)/chord if usable else 0.
    angle = np.arctan(BASE*curvature)
    return dict(dt=dt, vx=vx, speed=speed, dh=dh, usable=usable,
                clipped=abs(angle)>np.pi/3, angle=np.clip(angle,-np.pi/3,np.pi/3))


def history(log):
    name, tokens = log
    rows, idx, poses = sensor_log('navtest',name)
    result = []
    for t in tokens:
        i = idx[t]
        assert i > 0
        prev, now = rows[i-1:i+1]
        dt = (now['timestamp']-prev['timestamp'])*1e-6
        assert dt > 0 and now['log_name']==name==prev['log_name']
        h = estimate(poses[i-1],poses[i],dt,now['ego_dynamic_state'][0])
        result.append(dict(token=t, log=name, previous=prev['token'], time_us=now['timestamp'],
                           x=poses[i,0], y=poses[i,1], heading=poses[i,2], **h))
    return result


def inputs():
    df = pd.read_csv(ROOT/'pairs.csv',dtype={'token':str}).set_index('token',verify_integrity=True)
    with connect('v4',compact=True) as (db,meta):
        assert meta['id']==SNAPSHOT
        records = {r['token']:dict(r) for r in db.execute(
            'select token,log_name,time_us,nc,dac,trajectory from scenes')}
    assert set(records)==set(df.index) and len(df)==12146
    groups = [(name, list(d.index)) for name,d in df.groupby('log')]
    with mp.get_context('fork').Pool(6) as pool:
        h = pd.DataFrame([item for batch in pool.imap(history,groups) for item in batch])
    h.to_csv(ROOT/'history_input.csv',index=False)
    print(h[['dt','vx','speed','dh','angle']].describe(),h.usable.sum(),h.clipped.sum())
    with np.load(ROOT/'paths.npz') as paths:
        for r in h.itertuples():
            src = records[r.token]
            assert src['time_us']==r.time_us and src['log_name']==r.log
            pred = np.frombuffer(src['trajectory'],'<f4').reshape(8,3)
            path = paths[r.token]
            np.testing.assert_array_equal(path[1:9],pred)
            samples[r.token] = dict(token=r.token,log_name=r.log,meta=meta,
                                    context=dict(time_us=r.time_us,pose=[r.x,r.y,r.heading]),
                                    angle=r.angle,pred=pred,ref=path[9:],dac=src['dac'],nc=src['nc'])
    return df


def score(token, verify=False):
    from env.evaluation.research_traffic import metric_cache
    from env.evaluation.v4_turns import components, dynamics
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    f = samples[token]
    sim,scorer,policy = components()
    cache = metric_cache(f)
    assert cache.ego_state.car_footprint.vehicle_parameters.wheel_base == BASE
    pred = Trajectory(poses=f['pred'])
    def run():
        res,s = pdm_score(cache,pred,sim.proposal_sampling,sim,scorer,traffic_agents_policy=policy)
        xyz = relative(s[:,:3],f['context']['pose'])
        return float(res.drivable_area_compliance.iloc[0]),float(res.no_at_fault_collisions.iloc[0]),xyz,s

    if verify:
        dac,nc,xyz,s = run()
        np.testing.assert_allclose(xyz,f['ref'],rtol=0,atol=1e-8)
        assert (dac,nc)==(f['dac'],f['nc']) and s[0,7]==0
    track = sim._tracker.track_trajectory
    def initial(now,nxt,state):
        if now.index==0 and len(state)==2:
            assert state[1,7]==0
            state[1,7] = f['angle']
        return track(now,nxt,state)

    sim._tracker.track_trajectory = initial
    try:
        dac,nc,xyz,s = run()
    finally:
        del sim._tracker.track_trajectory
    assert s[0,7]==f['angle'] and np.isfinite(s).all()
    np.testing.assert_allclose(xyz[0],0,atol=1e-5)
    if not f['angle']:
        np.testing.assert_allclose(xyz,f['ref'],rtol=0,atol=1e-8)
        assert (dac,nc)==(f['dac'],f['nc'])
    p = np.vstack((np.zeros(3),f['pred']))
    err = xyz[::5,:2]-p[:,:2]
    lat = err[:,1]*np.cos(p[:,2])-err[:,0]*np.sin(p[:,2])
    d = dynamics(xyz[::5])
    row = dict(token=token,dac_h=dac,nc_h=nc,lat_h=max(abs(lat)),lat2_h=abs(lat[4]),
               fde_h=np.linalg.norm(err[-1]),jy_h=d['jy'],jx_h=d['jx'],radius_h=d['radius'])
    return row,xyz


def main():
    df = inputs()
    turn = (df.p_yaw.abs()>=30)&(df.p_speed>=2)
    bad = (df.nc<1)|(df.dac<1)
    probe = [t for _,g in df.groupby([turn,bad]) for t in g.index[:4]]
    assert len(probe)==16
    for t in probe:
        score(t,True)
    print('probe passed',len(probe))
    rows,paths = [],{}
    with mp.get_context('fork').Pool(20) as pool:
        for row,xyz in pool.imap_unordered(score,list(df.index),chunksize=8):
            rows.append(row)
            paths[row['token']] = xyz
            if len(rows)%1000==0:
                print(len(rows))
    assert set(paths)==set(df.index)
    pd.DataFrame(rows).sort_values('token').to_csv(ROOT/'history.csv',index=False)
    np.savez_compressed(ROOT/'history_paths.npz',**paths)
    print('complete',len(paths))


if __name__ == '__main__':
    main()
