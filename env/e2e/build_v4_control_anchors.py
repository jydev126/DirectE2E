"""Fit train-only control primitives and separately run the navtrain-val gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import sqlite3
import time
import zlib

import numpy as np
import torch
from sklearn.cluster import KMeans
from env.navsim.build_road_sdf_v4 import atomic, manifest, read, save, sha
from mmdet3d.models.fbbev.planner_head.kinematic_bicycle import KinematicBicycle, latent
from mmdet3d.models.fbbev.planner_head.mmp_geometry import headings

NAMES = ('<0.5','0.5-5','5-10','>=10')


def samples(cfg, split):
    rows = manifest(cfg['manifests'],split)
    data = []
    with sqlite3.connect(Path(cfg['index']).resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        stream = db.execute('SELECT token,data FROM scenes WHERE split=? ORDER BY rowid',(split,))
        for rec,(tok,blob) in zip(rows,stream,strict=True):
            assert tok==rec['token']
            history,target = pickle.loads(zlib.decompress(blob))
            data.append((history[-1]['ego_dynamic_state'][:2],target))
    speed,gt = [np.asarray(a,dtype=np.float32) for a in zip(*data)]
    assert np.isfinite(speed).all() and np.isfinite(gt).all()
    return rows,speed,gt


def inverse(v0,gt):
    delta = np.diff(gt,axis=1,prepend=np.zeros_like(gt[:,:1]))
    v = np.linalg.norm(delta[...,:2],axis=-1)/.5
    prev = np.concatenate([v0[:,None].clip(min=0),v[:,:-1]],axis=1)
    a = ((v-prev)/.5).clip(-5,4)
    mid = .5*(prev+v)
    angle = delta[...,2]
    rate = np.arctan2(np.sin(angle),np.cos(angle))/.5
    lim = np.minimum(.185,4.5/(mid**2+1))
    u = np.where(mid>.5,(rate/mid.clip(min=.5)/lim).clip(-1,1),0)
    return np.concatenate([a/4.5,u],axis=1)


def fit(cfg):
    path = Path(cfg['control_anchors'])
    train = Path(cfg['manifests'])/'train_manifest.json'
    if path.exists() or (path.parent/'fit.json').exists():
        raise FileExistsError('Use the original fit artifact for validation')
    rows,speed,gt = samples(cfg,'train')
    assert len(gt)==85109
    feats = inverse(speed[:,0],gt)
    assert feats.dtype==np.float32 and feats.shape==(85109,16)
    model = KMeans(n_clusters=63,random_state=0,n_init=20,algorithm='lloyd').fit(feats)
    center = model.cluster_centers_
    anchor = np.stack([center[:,:8]*4.5,center[:,8:]],axis=-1)
    anchor = np.concatenate([anchor,np.tile(np.array([-4.5,0],np.float32),(1,8,1))])
    assert anchor.shape==(64,8,2) and np.isfinite(anchor).all()
    z = latent(torch.from_numpy(anchor)).numpy()
    effective = np.tanh(z)
    effective[:,:,0] = 4.5*effective[:,:,0]-.5
    diff = np.abs(effective-anchor)
    atomic(path,lambda f:np.savez(f,anchors=anchor,z0=z,effective=effective))
    info = dict(split='train',frames=len(gt),logs=len({r['log'] for r in rows}),seed=0,n_init=20,
        clusters=63,inertia=float(model.inertia_),max_mapping_delta=diff.max((0,1)).tolist(),
        mapped_cells_over_1e_5=int((diff>1e-5).sum()),sha256=sha(path),train_manifest=sha(train),
        train_data_sha256=hashlib.sha256(speed.tobytes()+gt.tobytes()).hexdigest(),
        train_cluster_counts=np.bincount(model.labels_).tolist())
    save(path.parent/'fit.json',info)
    print('fit',info['sha256'],'anchor effective delta',info['max_mapping_delta'],flush=True)


def replay(i):
    from env.e2e.v3_road_dac import (no_device,Trajectory,get_trajectory_as_array,transform_trajectory,
                                      PDMSimulator,SAMPLING)
    no_device()
    rec = RECORDS[i]
    assert rec['split']=='val' and 'navtest' not in rec['path'].lower()
    blob = Path(rec['path']).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==rec['sha256']
    cache = pickle.loads(lzma.decompress(blob))
    ego = cache.ego_state
    np.testing.assert_allclose(ego.dynamic_car_state.rear_axle_velocity_2d.array,SPEED[i],rtol=0,atol=1e-5)
    poses = np.concatenate([CONTROL[i],STATIC])
    pred = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(poses=p),ego),
                                            SAMPLING,ego.time_point) for p in poses])
    ref = get_trajectory_as_array(cache.trajectory,SAMPLING,ego.time_point)
    sim = PDMSimulator(SAMPLING).simulate_proposals(np.concatenate([ref[None],pred]),ego)[1:]
    xy = sim[...,:2]-pred[...,:2]
    lat = xy[...,1]*np.cos(pred[...,2])-xy[...,0]*np.sin(pred[...,2])
    no_device()
    return np.stack([np.linalg.norm(xy,axis=-1),np.abs(lat)],-1).reshape(2,64,41,2)


def stratified(bins,n):
    ideal = np.bincount(bins)*n/len(bins)
    counts = ideal.astype(int)
    counts[np.argsort(counts-ideal,kind='stable')[:n-counts.sum()]]+=1
    rng = np.random.default_rng(0)
    return np.concatenate([rng.choice(np.flatnonzero(bins==k),size=size,replace=False)
                           for k,size in enumerate(counts)])


def quant(x):
    return dict(zip(('p25','p50','p75','p90','p95'),np.quantile(x,[.25,.5,.75,.90,.95]).tolist()))


def track_stats(values):
    pos,lat = values[...,0],values[...,1]
    return dict(pos_err=quant(pos),pos_err_future=quant(pos[...,1:]),max_pos=quant(pos.max(-1)),
                mean_pos=quant(pos[...,1:].mean(-1)),end_pos=quant(pos[...,-1]),
                lat_err=quant(lat),max_lat=quant(lat.max(-1)),end_lat=quant(lat[...,-1]))


@torch.no_grad()
def validate(cfg):
    global RECORDS,CONTROL,STATIC,SPEED
    from env.e2e.v3_road_dac import no_device
    no_device()
    root = Path(cfg['road_cache'])
    from env.e2e.v4_1.migration import SOURCE
    from env.e2e.v4_1.recipes import GT
    road = read(root/'manifest.json')
    assert sha(Path(cfg['cache'])/'release.json') == GT
    smoke = dict(passed=sha(root/'manifest.json')==read(Path(cfg['cache'])/'release.json')['manifest'], release=GT)
    assert road['complete'] and road['passed'] and smoke['passed']
    path = Path(cfg['control_anchors'])
    fit_info = read(path.parent/'fit.json')
    assert sha(path)==fit_info['sha256']
    rows,SPEED,gt = samples(cfg,'val')
    RECORDS = [r for r in read(cfg['metric_index'])['records'] if r['split']=='val']
    for row,rec in zip(rows,RECORDS,strict=True):
        assert row['token']==rec['token'] and row['log']==rec['log'] and row['metric_cache']==rec['path']
    bins = np.searchsorted([.5,5.,10.],np.linalg.norm(SPEED.astype(float),axis=1),side='right')
    assert len(bins)==18179 and (bins==3).sum()==1293
    with np.load(path) as data:
        z = latent(torch.from_numpy(data['anchors']))
        np.testing.assert_array_equal(z.numpy(),data['z0'])
    static_path = Path(SOURCE['cache'])/'navtrain_anchors_64_disp.npy'
    old = torch.from_numpy(np.load(static_path)).cumsum(1)
    STATIC = torch.cat([old,headings(old)[...,None]],-1).numpy()
    np.testing.assert_allclose(STATIC[...,:2],np.load(Path(SOURCE['cache'])/'navtrain_anchors_64.npy'),atol=1e-5)
    bike = KinematicBicycle().eval()
    batches = []
    for vx in torch.from_numpy(SPEED[:,0]).split(128):
        result = bike(z[None].expand(len(vx),-1,-1,-1),vx)
        batches.append(result['traj_8'].numpy())
    CONTROL = np.concatenate(batches)
    assert CONTROL.shape==(18179,64,8,3) and np.isfinite(CONTROL).all()
    out = Path(cfg['work_dir'])/'gate_a'
    byspeed = {'all':bins>=0,**{name:bins==i for i,name in enumerate(NAMES)}}
    coverage = {}
    ades = {}
    for name,p in [('control',CONTROL),('static',STATIC[None])]:
        err = np.linalg.norm(p[...,:2]-gt[:,None,:,:2],axis=-1).mean(-1)
        ades[name] = err
        coverage[name] = {k:dict(n=int(mask.sum()),minADE=float(err[mask].min(1).mean(dtype='d')))
                          for k,mask in byspeed.items()}
    print('coverage',coverage,flush=True)
    chosen = stratified(bins,500)
    assert len(set(chosen))==500
    with ProcessPoolExecutor(max_workers=24,mp_context=multiprocessing.get_context('fork')) as pool:
        traces = np.stack(list(pool.map(replay,chosen)))
    assert traces.shape==(500,2,64,41,2) and np.isfinite(traces).all()
    atomic(out/'anchor_val.npz',lambda f:np.savez(f,tokens=np.array([r['token'] for r in rows]),speed=SPEED,
                                                  indices=chosen,traces=traces,**ades))
    track = {}
    for j,name in enumerate(('control','static')):
        track[name] = {k:dict(n=int(mask[chosen].sum()),**track_stats(traces[mask[chosen],j]))
                       for k,mask in byspeed.items()}
    a,b = track['control']['all'],track['static']['all']
    gaps = {k:coverage['control'][k]['minADE']-coverage['static'][k]['minADE'] for k in byspeed}
    checks = dict(smoke=smoke['passed'],sdf_intact=road['frames']==road['stats']['all']['valid']==103288,
        gt_intrusion=road['stats']['all']['intrusion_rate']<.01,coverage=gaps['all']<=.15,
        fast_coverage=gaps['>=10']<=.25,pos_err=a['pos_err']['p50']<.30,
        tracking_improved=a['pos_err']['p50']<b['pos_err']['p50'] and a['max_lat']['p50']<b['max_lat']['p50'])
    summary = dict(passed=all(checks.values()),checks=checks,coverage=coverage,gaps=gaps,tracking=track,
        sampling='500 val frames proportional largest-remainder speed bins, seed 0, all 64 per frame. pos_err pools 41 states. max_lat per trajectory.',
        anchor=fit_info,old_anchor_sha256=sha(static_path),smoke=smoke,road=road['stats'],
        road_manifest=sha(root/'manifest.json'),geometry_sources=[sha(__file__),sha('mmdet3d/models/fbbev/planner_head/kinematic_bicycle.py')],
        val_manifest=sha(Path(cfg['manifests'])/'val_manifest.json'),trace_sha256=sha(out/'anchor_val.npz'))
    no_device()
    save(out/'summary.json',summary)
    print('track',a,b,'checks',checks,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--stage',choices=['fit','validate'],required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
    cfg = read(args.config)
    assert Path(cfg['work_dir'])==Path('work_dirs/e2e/navsim_v4_kinematic')
    assert Path(cfg['control_anchors']).parent==Path(cfg['work_dir'])/'anchors'
    (fit if args.stage=='fit' else validate)(cfg)

