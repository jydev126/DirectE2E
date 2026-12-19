"""Per-token traffic replay from the official cache and the frozen winning poses."""
from functools import lru_cache
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np

from .research_scene import HARD, STORE, relative
from .research_store import digest, identity, key, read, require
from .research_query import frame

TEST = Path('work_dirs/navsim/epdms_navtest/metric_cache')
VAL = Path('work_dirs/navsim/metric_cache_navtrain/token_index.json')


@lru_cache(3)
def registry(split, binding):
    if split == 'navtest':
        plan = read(TEST/'plan.json')
        require(plan['binding']==binding, 'navtest cache mismatch')
        return {t:b[0] for b in [plan['probe'],*plan['blocks']] for t in b}
    if split == 'navhard':
        index = read(HARD/'metric_cache/index.json')
        require(identity(index)==binding, 'navhard cache mismatch')
        return index
    require(split=='val' and digest(VAL)==binding, 'val cache mismatch')
    return {r['token']:r for r in read(VAL)['records'] if r['split']=='val'}


def metric_cache(f):
    m,t = f['meta'],f['token']
    split,binding = m['split'],m['metric_cache']
    if split=='val' and not binding:
        binding = digest(VAL)
    rec = registry(split,binding)[t]
    if split=='navtest':
        block = read(TEST/'blocks'/(rec+'.json'))
        require(block['binding']==binding, 'cache block mismatch')
        rec = block['records'][t]
    path = Path(rec['path'])
    require(path.parent.name==t and path.parents[2].name==f['log_name'], 'wrong traffic log')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==rec['sha256'], 'traffic SHA mismatch')
    cache = pickle.loads(lzma.decompress(raw))
    if split!='val':
        require(cache.timepoint.time_us==f['context']['time_us'], 'traffic timestamp mismatch')
    return cache


def extract(scorer, pose):
    """Capture proposal 1 before the separate human-penalty pass overwrites scorer state."""
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_scorer as api
    obs = scorer._observation
    ignored = set(obs.collided_track_ids)
    actors, steps, events, ego = {}, [], [], []
    area = api.EgoAreaIndex
    for step in range(41):
        layer = obs[step]
        body = scorer._ego_polygons[1,step]
        ego.append(relative(np.asarray(body.exterior.coords)[:-1,:2],pose).round(4).tolist())
        shapes = {}
        contacts = set(layer.intersects(body))
        for token in layer.tokens:
            if obs.red_light_token in token:
                continue
            obj = obs.unique_objects[token]
            polygon = layer[token]
            actors[token] = obj.tracked_object_type.name
            shapes[token] = relative(np.asarray(polygon.exterior.coords)[:-1,:2],pose).round(4).tolist()
            if token not in contacts or token in ignored:
                continue
            kind = api.get_collision_type(scorer._states[1,step],body,obj,polygon).name
            crossing = any(scorer._ego_areas[1,step,k] for k in (area.MULTIPLE_LANES,area.NON_DRIVABLE_AREA))
            fault = kind in ('ACTIVE_FRONT_COLLISION','STOPPED_TRACK_COLLISION') or (
                    kind=='ACTIVE_LATERAL_COLLISION' and crossing)
            events.append(dict(step=step,token=token,kind=kind,fault=fault,category=actors[token]))
            ignored.add(token)
        steps.append(shapes)
    first = min((e['step'] for e in events if e['fault']),default=np.inf)
    require(first==scorer._collision_time_idcs[1], 'collision time disagrees with scorer')
    return dict(actors=actors,steps=steps,events=events,ego=ego,
                tracked=relative(scorer._states[1,:,:3],pose).tolist())


@lru_cache(2)
def config(split):
    if split=='navhard':
        import protocol
        return protocol.settings()
    from env.e2e.navsim_epdms_cache import official_config
    return official_config()


def replay(f):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    cache = metric_cache(f)
    split = f['meta']['split']
    kwargs = {}
    if split=='val':
        sampling = TrajectorySampling(time_horizon=4.,interval_length=.1)
        sim,scorer = PDMSimulator(sampling),PDMScorer(sampling,PDMScorerConfig())
    else:
        from hydra.utils import instantiate
        cfg = config(split)
        sim,scorer = instantiate(cfg.simulator),instantiate(cfg.scorer)
        sampling = sim.proposal_sampling
        policy = 'reactive' if split=='navhard' else 'non_reactive'
        kwargs['traffic_agents_policy'] = instantiate(cfg.traffic_agents_policy[policy],sampling)
    result = {}
    score = scorer.score_proposals
    def capture(*args,**kw):
        values = score(*args,**kw)
        if not result:
            result.update(extract(scorer,f['context']['pose']))
        return values
    scorer.score_proposals = capture
    pred = Trajectory(poses=np.asarray(f['arrays']['prediction'],dtype=np.float32))
    try:
        out = pdm_score(cache,pred,sampling,sim,scorer,**kwargs)
    finally:
        del scorer.score_proposals
    diagnostic = split=='val' and f['row']['pdms'] is None
    if split=='val':
        nc = out.no_at_fault_collisions
        if not diagnostic:
            np.testing.assert_allclose(out.score,f['row']['pdms'],atol=1e-6,rtol=0)
    else:
        metrics,states = out
        np.testing.assert_allclose(states,f['arrays']['states'],atol=1e-8,rtol=0)
        nc = metrics.no_at_fault_collisions.iloc[0]
    if not diagnostic:
        require(float(nc)==f['row']['v1_nc' if split=='val' else 'nc'], 'NC mismatch')
    result.update(nc=float(nc),diagnostic=diagnostic,token=f['token'],snapshot=f['meta']['id'],split=split)
    return result


def cache_path(snapshot,token):
    return STORE/'traffic'/digest(__file__)/key(snapshot)/(key(token)+'.json.gz')


def build(run,split,token):
    f = frame(run,split,token)
    path = cache_path(f['meta']['id'],token)
    result = replay(f)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),2))
    tmp.replace(path)
    return result


def main():
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    for line in sys.stdin:
        try:
            result = build(*json.loads(line))
            print('TRAFFIC '+json.dumps(dict(events=result['events'],nc=result['nc'],tracks=len(result['actors']))),flush=True)
        except Exception as exc:
            traceback.print_exc()
            print('TRAFFIC '+json.dumps(dict(error=str(exc)[:300])),flush=True)


if __name__=='__main__':
    main()
