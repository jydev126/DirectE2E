"""V4 Ep8 navtest paired rear-axle diagnostics. Run in research_traffic.sh's v2 CPU environment."""
import json
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from env.evaluation.research_query import connect
from env.evaluation.research_scene import relative
from env.evaluation.research_store import unpack

OUT = Path('eval_results/e2e/navsim_v4_kinematic/tracking_all')


def dynamics(p):
    ds = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    dh = np.diff(np.unwrap(p[:, 2]))
    v = ds * 2
    k = dh / ds.clip(.5)
    k[v < 1] = 0
    ay = v * dh * 2
    def peak(a):
        return np.max(np.abs(a))

    return dict(radius=1/peak(k) if peak(k)>1e-8 else np.nan, speed=v.mean(), yaw=np.degrees(dh.sum()),
                k0=k[0], k1=k[1], dk=peak(np.diff(k)*2), ay=peak(ay),
                jy=peak(np.diff(ay)*2), jx=peak(np.diff(v, n=2)*4),
                ax=peak(np.diff(v)*2), rate=peak(dh)*2)


frames = {}


def collect():
    rows = []
    paths = {}
    with connect('v4') as (db, m):
        assert m['id'] == '450932cd103f0db6f8eba4769f51ff913de5efc8e3255da062ef3fffa045177f'
        print(m['id'], m['fields'][:3])
        for r in db.execute('select token,log_name,dac,nc,trajectory from scenes'):
            p = np.vstack((np.zeros(3), np.frombuffer(r['trajectory'], '<f4').reshape(8, 3)))
            a = dynamics(p)
            d = db.execute('select context,data from details join scenes on scenes.rowid=details.id where token=?',
                           (r['token'],)).fetchone()
            arr = unpack(d['data'], m['fields'])
            np.testing.assert_allclose(arr['prediction'], p[1:])
            s = np.array(arr['states'])
            frames[r['token']] = dict(meta=m, token=r['token'], log_name=r['log_name'],
                                      context=json.loads(d['context']), row=dict(r),
                                      arrays=dict(prediction=p[1:], states=s))
            t = relative(s[:, :3], json.loads(d['context'])['pose'])
            np.testing.assert_allclose(t[0], 0, atol=1e-4)
            q = t[::5]
            err = q[:, :2]-p[:, :2]
            lat = (err[:, 1]*np.cos(p[:, 2])-err[:, 0]*np.sin(p[:, 2]))*np.sign(a['yaw'])
            steer = s[:, 7]
            turns = np.diff(steer)
            active = np.sign(turns[abs(turns) > .01])
            rows.append(dict(token=r['token'], log=r['log_name'], dac=r['dac'], nc=r['nc'],
                             **{'p_'+k:v for k,v in a.items()},
                             **{'t_'+k:v for k,v in dynamics(q).items()},
                             lat=max(abs(lat)), end=lat[-1], lat1=lat[2], lat2=lat[4],
                             fde=np.linalg.norm(err[-1]), steer0=steer[0], steer_max=max(abs(steer)),
                             reversals=np.count_nonzero(np.diff(active)), steer_rate=max(abs(turns))*10))
            paths[r['token']] = np.vstack((p,t))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'pairs.csv', index=False)
    np.savez_compressed(OUT/'paths.npz', **paths)
    print(len(df), df.log.nunique(), df.dac.value_counts(), df.nc.value_counts())


@lru_cache(None)
def components():
    from env.evaluation.research_traffic import config
    from hydra.utils import instantiate

    cfg = config('navtest')
    sim, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    sampling = sim.proposal_sampling
    return sim, scorer, instantiate(cfg.traffic_agents_policy.non_reactive, sampling)


def counterfactual(token):
    from env.evaluation.research_traffic import metric_cache
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    f = frames[token]
    cache = metric_cache(f)
    sim, scorer, policy = components()
    sampling = sim.proposal_sampling
    pred = Trajectory(poses=np.asarray(f['arrays']['prediction'], dtype=np.float32))
    simulate = sim.simulate_proposals

    def replace(ref, initial):
        states = simulate(ref, initial)
        if len(ref) == 2:
            np.testing.assert_allclose(states[1], f['arrays']['states'], atol=1e-8, rtol=0)
            states[1, :, :3] = ref[1, :, :3]
        return states

    def run():
        result, _ = pdm_score(cache, pred, sampling, sim, scorer, traffic_agents_policy=policy)
        return [float(result[k].iloc[0]) for k in ('drivable_area_compliance','no_at_fault_collisions')]

    np.testing.assert_allclose(run(), [f['row']['dac'], f['row']['nc']])
    sim.simulate_proposals = replace
    try:
        return token, *run()
    finally:
        del sim.simulate_proposals


def wheel_score(token):
    from env.evaluation.research_traffic import metric_cache
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    f = frames[token]
    sim, scorer, policy = components()
    cache = metric_cache(f)
    pred = Trajectory(poses=np.asarray(f['arrays']['prediction'], dtype=np.float32))
    track = sim._tracker.track_trajectory

    def initial_angle(now, nxt, state):
        if now.index == 0 and len(state) == 2:
            state[1,7] = f['wheel']
        return track(now,nxt,state)

    sim._tracker.track_trajectory = initial_angle
    try:
        result, states = pdm_score(cache, pred, sim.proposal_sampling, sim, scorer, traffic_agents_policy=policy)
    finally:
        del sim._tracker.track_trajectory
    local = relative(states[:,:3], f['context']['pose'])
    np.testing.assert_allclose(local, f['alt'], atol=1e-4, rtol=0)
    return token, float(result.drivable_area_compliance.iloc[0]), float(result.no_at_fault_collisions.iloc[0])


def warm():
    """Change initial wheel angle only. Check local-coordinate replay before interpreting it."""
    from env.evaluation.research_traffic import metric_cache
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        SimulationIteration, TimeDuration)
    from scipy.interpolate import interp1d
    df = pd.read_csv(OUT/'pairs.csv', dtype={'token':str})
    df = df[(df.p_yaw.abs() >= 30) & (df.p_speed >= 2)].copy()
    sim, _, _ = components()
    ego = metric_cache(frames[df.token.iloc[0]]).ego_state
    model = sim._motion_model
    model._vehicle = ego.car_footprint.vehicle_parameters
    tracker = sim._tracker
    tracker._discretization_time = .1
    with np.load(OUT/'paths.npz') as z:
        paths = np.stack([z[t] for t in df.token])
    plan = paths[:, :9]
    ref = np.zeros((len(df),41,11))
    ref[:,:,:3] = interp1d(np.arange(9)*5, plan, axis=1)(np.arange(41))
    dt = TimeDuration.from_s(.1)

    def simulate(angle):
        tracker.update(ref)
        states = np.zeros_like(ref)
        states[:,0,3:] = np.stack([frames[t]['arrays']['states'][0,3:] for t in df.token])
        states[:,0,7] = angle
        now = SimulationIteration(ego.time_point, 0)
        for i in range(40):
            nxt = SimulationIteration(now.time_point + dt, i+1)
            command = tracker.track_trajectory(now,nxt,states[:,i])
            states[:,i+1] = model.propagate_state(states[:,i], command, dt)
            now = nxt
        return states[:,:,:3]

    baseline = simulate(0.)
    init = np.arctan(model._vehicle.wheel_base*df.p_k0.to_numpy())
    alt = simulate(init)
    print('wheelbase',model._vehicle.wheel_base)
    df['replay_error'] = np.linalg.norm(baseline[:,:,:2]-paths[:,9:,:2],axis=2).max(1)
    for key, states in [('cold',baseline),('warm',alt)]:
        q = states[:,::5]
        err = q[:,:,:2]-plan[:,:,:2]
        df[key] = abs(err[:,:,1]*np.cos(plan[:,:,2])-err[:,:,0]*np.sin(plan[:,:,2])).max(1)
        df[key+'_jy'] = [dynamics(x)['jy'] for x in q]
    print(df[['lat','replay_error','cold','warm','cold_jy','warm_jy']].quantile([.5,.95,1]))
    assert df.replay_error.max() < 1e-4
    print('improved', (df.warm<df.cold).sum())
    df[['token','replay_error','cold','warm','cold_jy','warm_jy']].to_csv(OUT/'wheel.csv',index=False)

    for token, angle, expected, poses in zip(df.token,init,alt,plan,strict=True):
        frames[token].update(wheel=angle, alt=expected)
        frames[token]['arrays']['prediction'] = poses[1:]
    print(wheel_score(df.token.iloc[0]))
    with mp.get_context('fork').Pool(8) as pool, (OUT/'wheel_score.csv').open('w') as out:
        print('token,dac_wheel,nc_wheel',file=out)
        for i,row in enumerate(pool.imap_unordered(wheel_score,df.token,chunksize=8)):
            print(*row,sep=',',file=out)
            if i%500==0:
                print(i,row)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    if '--wheel' in sys.argv:
        with connect('v4') as (db, m):
            assert m['id'] == '450932cd103f0db6f8eba4769f51ff913de5efc8e3255da062ef3fffa045177f'
            df = pd.read_csv(OUT/'pairs.csv',dtype={'token':str})
            selected = set(df[(df.p_yaw.abs()>=30)&(df.p_speed>=2)].token)
            for r in db.execute('select token,log_name,context,data from scenes join details on scenes.rowid=details.id'):
                if r['token'] not in selected:
                    continue
                arr = unpack(r['data'],m['fields'])
                frames[r['token']] = dict(meta=m, token=r['token'], log_name=r['log_name'],
                                          context=json.loads(r['context']),arrays=dict(states=np.array(arr['states'])))
        warm()
        sys.exit()
    collect()
    assert len(frames) == 12146
    tokens = list(frames)
    print(counterfactual(tokens[0]))
    with mp.get_context('fork').Pool(16) as pool, (OUT/'reference.csv').open('w') as out:
        print('token,dac_ref,nc_ref', file=out)
        for i, row in enumerate(pool.imap_unordered(counterfactual, tokens, chunksize=8)):
            print(*row, sep=',', file=out)
            if i % 500 == 0:
                out.flush()
                print(i, row)
