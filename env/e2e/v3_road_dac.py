"""CPU-only, immutable navtrain-val audit of y_road versus official DAC."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import lzma
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import numpy as np
import shapely as sh
from navsim.common.dataclasses import Scene, Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from env.e2e.listwise_cache import atomic_json, digest, read

CAR = get_pacifica_parameters()
R = math.hypot(5.176/8,2.297/2)
OFFSETS = np.array([-.375,-.125,.125,.375])*5.176+1.461
LAYERS = [Layer.ROADBLOCK,Layer.INTERSECTION,Layer.DRIVABLE_AREA,Layer.CARPARK_AREA]
SAMPLING = TrajectorySampling(time_horizon=4., interval_length=.1)
INTER = np.arange(41)%5 != 0
MAPS = {}


def no_device():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for fd in Path('/proc/self/fd').iterdir():
        try:
            name=os.readlink(fd)
        except OSError:
            continue
        assert not name.startswith('/dev/alixpu_ppu'), name


def corners(states):
    return state_array_to_coords_array(states,CAR)[...,:4,:]


def centers(p):
    h=p[...,2]
    return p[...,None,:2] + np.stack([np.cos(h),np.sin(h)],-1)[...,None,:]*OFFSETS[:,None]


def outside(polys,coords):
    flat=coords.reshape(-1,2)
    result=np.zeros(len(flat),bool)
    for poly in polys:
        sh.prepare(poly)
        result |= sh.contains_xy(poly,flat[:,0],flat[:,1])
    return (~result).reshape(coords.shape[:-1])


def circle_fail(polys,c):
    # A disc is inside the polygon union iff its center is covered and its
    # distance to the exterior (including holes) is at least R.
    if not len(polys):
        return np.ones(len(c),bool)
    region=sh.union_all([p if p.is_valid else sh.make_valid(p) for p in polys])
    sh.prepare(region)
    points=sh.points(c.reshape(-1,2))
    fail=(~sh.covers(region,points))|(sh.distance(sh.boundary(region),points)<R)
    return fail.reshape(len(c),-1).any(1)


def inspect_frame(i,city,origin):
    rec=records[i]
    path=Path(rec['path'])
    assert rec['split']=='val' and 'navtest' not in str(path) and path.parent.name==tokens[i]
    with path.open('rb') as f:
        blob=f.read()
    import hashlib
    assert hashlib.sha256(blob).hexdigest()==rec['sha256']
    cache=pickle.loads(lzma.decompress(blob))
    ego=cache.ego_state
    origin_err=float(np.abs(np.array(ego.rear_axle.serialize())-origin).max())
    assert origin_err < 1e-5,(origin_err,rec['token'])
    area=cache.drivable_area_map
    use=area.get_indices_of_map_type(LAYERS)
    polys=[area._geometries[j] for j in use]
    ids=np.flatnonzero(pop[i])
    poses=all_poses[i,ids]
    pred=np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(poses=p),ego),SAMPLING,
                                           ego.time_point) for p in poses])
    ref=get_trajectory_as_array(cache.trajectory,SAMPLING,ego.time_point)
    sim=PDMSimulator(SAMPLING).simulate_proposals(np.concatenate([ref[None],pred]),ego)[1:]
    # Use the exact official corner predicates (no center or lane constraint).
    cc=np.concatenate((corners(pred),corners(sim)),axis=1)
    bad=outside(polys,cc).any(-1)
    if i%100==0 or i==17:
        direct=~area.points_in_polygons(cc)[use].any(0).all(-1)
        np.testing.assert_array_equal(direct,bad)
    open_bad,closed_bad=np.split(bad,2,axis=1)
    assert closed_bad.any(1).all(),(rec['token'],ids[~closed_bad.any(1)])
    # Evaluate original poses independently from timestamps at the 8 knots.
    yaw=ego.rear_axle.heading
    c,s=math.cos(yaw),math.sin(yaw)
    world=poses.astype('d')
    world[...,:2]=world[...,:2]@np.array([[c,s],[-s,c]])+origin[:2]
    world[...,2]+=yaw
    wc=corners(world)
    off=outside(polys,wc)
    body_bad=off.any((1,2))
    local=centers(poses.astype('d'))
    outside_rect=((local<[-19.875,-35.875])|(local>[51.875,35.875])).any((1,2,3))
    centers_abs=centers(world)
    disc= circle_fail(polys,centers_abs)
    # Reuse the exact vector definition from the cache builder, before rasterization.
    raw,tree=MAPS[city]
    x,y=origin[:2]
    rp=raw[tree.query(sh.box(x-80,y-80,x+80,y+80),predicate='intersects')]
    raw_off=outside(rp,wc)
    raw_disc=circle_fail(rp,centers_abs)
    start=open_bad[:,0]
    interp=open_bad[:,INTER].any(1)
    knots=open_bad[:,5::5].any(1)
    # Bucket 4 contains all safe knots; isolate open-loop 10 Hz and t=0
    # exceptions to the stronger claim of tracking-only errors.
    bucket=np.where(~valid[i],1,np.where(outside_rect,2,np.where(body_bad,3,4)))
    return dict(frame=np.full(len(ids),i),mode=ids,bucket=bucket,official_disc=disc,
        official_corners=body_bad,raw_corners=raw_off.any((1,2)),raw_disc=raw_disc,
        layer_difference=(off&~raw_off).any((1,2)),raw_and_official=(off&raw_off).any((1,2)),
        start=start,intermediate=interp,sampled_knots=knots,open_10hz=open_bad.any(1),
        closed_10hz=closed_bad.any(1),first_closed=closed_bad.argmax(1),
        origin_error=np.full(len(ids),origin_err)), Counter(t.name for t in area.map_types)


def log_job(arg):
    name,indices=arg
    no_device()
    with (Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(name+'.pkl')).open('rb') as stream:
        frames=pickle.load(stream)
    needed={tokens[i] for i in indices}
    by_token={r['token']:(r['map_location'],Scene._build_ego_status(r).ego_pose)
              for r in frames if r['token'] in needed}
    del frames
    results=[]
    layers=Counter()
    for i in indices:
        row,counts=inspect_frame(i,*by_token[tokens[i]])
        results.append(row)
        layers.update(counts)
    no_device()
    return {k:np.concatenate([r[k] for r in results]) for k in results[0]},layers

def main(a):
    global valid,records,pop,tokens,all_poses
    no_device()
    start_time=time.time()
    summary=read(a.val/'val_summary.json')
    cfg=read(a.config)
    assert digest(a.config)==summary['release']['config_sha256']
    path=a.val/f"epoch_{summary['best_epoch']}"
    assert digest(path/'candidates.npz')==summary['best']['candidates_sha256']
    assert digest(path/'official.npz')==summary['best']['sha256']
    mp=Path(cfg['manifests'])/'val_manifest.json'
    assert digest(mp)==summary['release']['audit']['manifests']['val']
    manifest=read(mp)['records']
    index=a.metric/'token_index.json'
    assert digest(index)==summary['metric_index_sha256']
    records=[r for r in read(index)['records'] if r['split']=='val']
    with np.load(path/'candidates.npz') as c, np.load(path/'official.npz') as m:
        tokens=c['tokens']
        np.testing.assert_array_equal(tokens,m['tokens'])
        assert len(tokens)==len(set(tokens))==18179 and m['names'][1]=='DAC' and m['names'][0]=='NC'
        all_poses=c['poses']
        y=c['y'][...,0]==1
        chosen=c['selected']
        speed=np.linalg.norm(c['ego'][:,:2].astype('d'),axis=1)
        scores=m['metrics']
        assert scores.shape==(18179,64,7) and np.isfinite(scores).all()
    for tok,r,entry in zip(tokens,records,manifest,strict=True):
        assert tok==r['token']==entry['token'] and entry['log']==r['log'] and r['path']==entry['metric_cache']
    cache=Path(cfg['cache'])
    assert digest(cache/'identity.json')==summary['release']['audit']['cache_identity']
    ident=read(cache/'identity.json')
    vi=np.flatnonzero(np.array(ident['splits'])=='val')
    np.testing.assert_array_equal(np.array(ident['tokens'])[vi],tokens)
    valid=np.load(cache/'has_valid_map.npy',mmap_mode='r')[vi].astype(bool)
    dac=scores[...,1]==0
    mismatch=y&dac
    dao=dac & (scores[...,0]!=0) & (scores[...,6]==0) & (chosen[:,None]==np.arange(64))
    pop=mismatch|dao
    assert dao.sum()==585 and mismatch.sum()==115425 and (dao&mismatch).sum()==441
    logs=defaultdict(list)
    for i in np.flatnonzero(pop.any(1)):
        logs[records[i]['log']].append(i)
    print('population',int(pop.sum()),'frames',int(pop.any(1).sum()),'logs',len(logs),'shapely',sh.__version__,flush=True)
    for f in sorted(Path(os.environ['NUPLAN_MAPS_ROOT']).glob('*/*/map.gpkg')):
        name=f.parents[1].name
        api=Scene._build_map_api(name)
        raw=api._get_vector_map_layer(Layer.DRIVABLE_AREA).geometry.to_numpy()
        MAPS[name]=(raw,sh.STRtree(raw))
        print('map',name,len(raw),flush=True)
    assert len(MAPS)==4
    parts=[]
    layers=Counter()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        # Check a real mixed log before dispatching the rest.
        tasks=list(logs.items())
        first=pool.submit(log_job,tasks[0]).result()
        parts.append(first[0])
        layers.update(first[1])
        print('first log',len(first[0]['frame']),time.time()-start_time,flush=True)
        for data,counts in pool.map(log_job,tasks[1:]):
            parts.append(data)
            layers.update(counts)
            if len(parts)%10==0:
                print('completed logs',len(parts),len(tasks),time.time()-start_time,flush=True)
    d={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    ii,jj=d['frame'],d['mode']
    np.testing.assert_array_equal(np.sort(ii*64+jj),np.flatnonzero(pop))
    d.update(token=tokens[ii],speed=speed[ii],mismatch=mismatch[ii,jj],selected_dac_only=dao[ii,jj],
             has_valid_map=valid[ii],y_road=y[ii,jj],cache_row=vi[ii])
    no_device()
    file=a.val/'road_dac_gap_rows.npz'
    np.savez(file,**d)
    log=dict(frames=len(tokens),candidates=int(y.size),bad_geometry=int((~y).sum()),bad_official=int(dac.sum()),
        false_safe=int(mismatch.sum()),false_unsafe=int((~y&~dac).sum()),both_bad=int((~y&dac).sum()),
        both_safe=int((y&~dac).sum()),invalid_map_frames=int((~valid).sum()),layers=dict(layers),
        checked_frames=int(pop.any(1).sum()),max_origin_error=float(d['origin_error'].max()),seconds=time.time()-start_time,
        rows_sha256=digest(file),source_sha256=digest(__file__),workers=a.workers,
        evidence={str(f):digest(f) for f in (path/'candidates.npz',path/'official.npz',mp,index,
                'env/navsim/build_v2a_cache.py','mmdet3d/models/fbbev/planner_head/physical_potential_losses.py')})
    atomic_json(a.val/'road_dac_gap_checks.json',log)
    print(log,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('config','val','metric'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--workers',type=int,default=12)
    main(parser.parse_args())
