"""Immutable, row-aligned road-only sidecar for navtrain. CPU, no network or model."""
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
from navsim.common.dataclasses import Scene
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer

LAYERS = (Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA)
OFFSETS = np.array([-.480, .814, 2.108, 3.402], np.float32)
RADIUS = np.float32(1.318203797)
SHAPE = (288, 384)
SIZE = 256
MAPS = {}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    with tmp.open('wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False)+'\n').encode()))


def manifest(root, split):
    path = Path(root) / f'{split}_manifest.json'
    rows = read(path)['records']
    assert (len(rows), len({r['log'] for r in rows})) == {'val': (18179,214), 'train': (85109,978)}[split]
    assert len({r['token'] for r in rows}) == len(rows)
    assert all(r['split'] == split and r['index'] == i for i,r in enumerate(rows))
    return rows


def edt(mask):
    if not mask.any() or mask.all():
        return np.full(mask.shape, 50. if mask.all() else -50., np.float16)
    d = np.where(mask, distance_transform_edt(mask)-.5, .5-distance_transform_edt(~mask))*.25
    assert np.isfinite(d).all()
    return d.clip(-50,50).astype(np.float16)


def raster(city, pose):
    polys, tree = MAPS[city]
    x,y,h = pose
    c,s = np.cos(h),np.sin(h)
    rot = np.array([[c,-s],[s,c]])
    mask = np.zeros(SHAPE, np.uint8)
    patch = np.empty_like(mask)
    for idx in tree.query(sh.box(x-100,y-100,x+100,y+100), predicate='intersects'):
        for poly in sh.get_parts(polys[idx]):
            assert poly.geom_type == 'Polygon'
            patch.fill(0)
            for k,ring in enumerate([poly.exterior, *poly.interiors]):
                xy = (np.asarray(ring.coords)[:,:2]-pose[:2]) @ rot
                uv = np.rint((xy-[-20.,-36.])/.25-.5).astype(np.int32)
                cv2.fillPoly(patch, [uv], int(k==0))
            mask |= patch
    return edt(mask.astype(bool)), bool(mask.any())


def interp20(gt):
    a = np.concatenate([np.zeros_like(gt[0:1]),gt],axis=0)
    a[:,2] = np.unwrap(a[:,2])
    u = np.arange(1,21,dtype=np.float32)*.4
    i = np.minimum(7,u.astype(int))
    return a[i]+(a[i+1]-a[i])*(u-i)[:,None].astype(np.float32)


def margin(grid,poses):
    h = poses[...,2,None]
    x = poses[...,0,None] + np.cos(h)*OFFSETS
    y = poses[...,1,None] + np.sin(h)*OFFSETS
    valid = (x>=-19.875)&(x<=75.875)&(y>=-35.875)&(y<=35.875)
    u = ((x+20)*4-.5).clip(0,383)
    v = ((y+36)*4-.5).clip(0,287)
    i,j = np.minimum(u.astype(int),382),np.minimum(v.astype(int),286)
    a,b = (u-i).astype(np.float32),(v-j).astype(np.float32)
    d = grid.astype(np.float32)
    value = ((1-b)*((1-a)*d[j,i]+a*d[j,i+1])+b*((1-a)*d[j+1,i]+a*d[j+1,i+1]))
    return np.where(valid,value-RADIUS,np.inf),valid


def rawframes(indices):
    bylog = defaultdict(dict)
    for i in indices:
        r = ROWS[i]
        bylog[r['log']][r['token']] = i
    for log,lookup in bylog.items():
        assert Path(log).name == log
        with (Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(log+'.pkl')).open('rb') as f:
            frames = pickle.load(f)
        for frame in frames:
            if frame['token'] in lookup:
                idx = lookup.pop(frame['token'])
                ego = Scene._build_ego_status(frame)
                yield idx, frame['map_location'], ego.ego_pose, ego.ego_velocity
        assert not lookup
        del frames


def smoke(gear, val, row_idx, metric):
    # Deliberately enrich the smoke with previous static misses, never use them to build labels.
    from env.e2e.v3_road_dac import corners, outside, no_device
    no_device()
    with np.load(gear/'road_dac_gap_rows.npz') as d:
        static = d['mismatch'] & (d['bucket']==3)
        frames,modes = d['frame'][static],d['mode'][static]
        old_vector_safe = (~d['raw_disc'] & ~d['raw_corners'])[static]
        np.testing.assert_array_equal(d['token'][static],np.array([r['token'] for r in val])[frames])
    assert len(frames)==12106
    with np.load(gear/'epoch_8/candidates.npz') as v:
        np.testing.assert_array_equal(v['tokens'],[r['token'] for r in val])
        pred,old,velocity = v['poses'],v['y'][...,0].astype(bool),v['ego'][:,:2]
    idx = [r for r in read(metric)['records'] if r['split']=='val']
    chosen = np.random.default_rng(0).choice(np.unique(frames),64,replace=False)
    lookup = {int(row_idx[i]):int(i) for i in chosen}
    stat = Counter()
    for uid,city,pose,vel in rawframes(lookup):
        k = lookup[uid]
        rec = idx[k]
        assert rec['token']==val[k]['token'] and rec['path']==val[k]['metric_cache']
        assert 'navtest' not in rec['path'].lower()
        blob = Path(rec['path']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==rec['sha256']
        cache = pickle.loads(lzma.decompress(blob))
        np.testing.assert_allclose(cache.ego_state.rear_axle.serialize(),pose,atol=1e-6,rtol=0)
        np.testing.assert_allclose(vel,velocity[k],atol=1e-6,rtol=0)
        np.testing.assert_allclose(cache.ego_state.dynamic_car_state.rear_axle_velocity_2d.array,vel,atol=1e-5,rtol=0)
        area = cache.drivable_area_map
        use = area.get_indices_of_map_type(list(LAYERS))
        polys = [area._geometries[j] for j in use]
        world = pred[k].astype(float)
        c,s = np.cos(pose[2]),np.sin(pose[2])
        world[...,:2] = world[...,:2]@np.array([[c,s],[-s,c]]) + pose[:2]
        world[...,2] += pose[2]
        cc = corners(world)
        official = ~outside(polys,cc).any((1,2))
        np.testing.assert_array_equal(official,area.points_in_polygons(cc)[use].any(0).all((1,2)))
        sdf,valid = raster(city,pose)
        assert valid and sdf.dtype==np.float16 and np.isfinite(sdf).all()
        d,inside = margin(sdf,pred[k])
        new = (d>=0).all((1,2))
        uncorrected,_ = margin(sdf.astype(np.float32)+np.sign(sdf)*.125,pred[k])
        inter = (uncorrected>=0).all((1,2))
        ids = modes[frames==k]
        group = old_vector_safe[frames==k]
        assert old[k,ids].all() and not official[ids].any()
        stat.update(frames=1, candidates=64, old_agree=int((old[k]==official).sum()),
                    new_agree=int((new==official).sum()), official_unsafe=int((~official).sum()),
                    old_miss=int((old[k]&~official).sum()),new_miss=int((new&~official).sum()),
                    old_false_alarm=int((~old[k]&official).sum()),new_false_alarm=int((~new&official).sum()),
                    outside_grid=int((~inside).any((1,2)).sum()), static=len(ids),
                    static_old_vector_safe=int(group.sum()),fixed_vector_safe=int((group&~new[ids]).sum()),
                    fixed_before_correction=int((~inter[ids]).sum()),fixed_after_correction=int((~new[ids]).sum()),
                    residual=int(new[ids].sum()))
    no_device()
    assert stat['frames']==64
    # Smoke checks direction and measures effect. Numeric promotion thresholds are evaluated separately.
    return dict(stat, tokens=[val[k]['token'] for k in chosen],seed=0,
                passed=bool(stat['new_miss']<stat['old_miss'] and stat['fixed_after_correction']>0
                            and stat['fixed_vector_safe']>0 and stat['fixed_after_correction']>=stat['fixed_before_correction']))


def shard_paths(k):
    p = ROOT/'shards'/f'{k:04d}'
    return p.with_suffix('.npy'), p.with_suffix('.json')


def inspect(k):
    p,j = shard_paths(k)
    meta = read(j)
    start = k*SIZE
    n = min(SIZE,len(ROWS)-start)
    assert meta['binding']==BINDING and meta['start']==start and meta['frames']==n
    assert meta['sha256']==sha(p)
    x = np.load(p,mmap_mode='r')
    assert x.shape==(n,*SHAPE) and x.dtype==np.float16
    assert np.isfinite(x).all() and np.abs(x).max()<=50
    np.testing.assert_array_equal((x>0).any((1,2)),meta['valid'])
    return meta


def build(k):
    f,j = shard_paths(k)
    if f.exists() and j.exists():
        return inspect(k)
    start = k*SIZE
    n = min(SIZE,len(ROWS)-start)
    x = np.empty((n,*SHAPE),np.float16)
    valid = np.zeros(n,bool)
    seen = np.zeros(n,bool)
    reverse = np.zeros(n,bool)
    intrusion = np.zeros(n,bool)
    uncovered = 0
    for i,city,pose,velocity in rawframes(range(start,start+n)):
        r = i-start
        assert not seen[r] and np.isfinite(velocity).all()
        x[r],valid[r] = raster(city,pose)
        d,ok = margin(x[r],interp20(GT[i]))
        intrusion[r] = valid[r] and (d<-.25).any()
        uncovered += int(not ok.all())
        reverse[r] = velocity[0]<-.1
        seen[r] = True
    assert seen.all() and np.isfinite(x).all()
    atomic(f,lambda stream: np.save(stream,x))
    meta = dict(binding=BINDING,sha256=sha(f),start=start,frames=n,valid=valid.tolist(),
                reverse=reverse.tolist(),intrusion=intrusion.tolist(),gt_outside_grid=uncovered)
    save(j,meta)
    return inspect(k)


def main(args):
    global ROOT,ROWS,GT,BINDING
    cfg = read(args.config)
    ROOT = Path(cfg['road_cache'])
    root = Path(cfg['cache'])
    assert ROOT==Path('work_dirs/navsim/road_sdf_v4_76m')
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and 16<=args.workers<=24
    cv2.setNumThreads(1)
    start = time.monotonic()
    old = read(root/'manifest.json')
    assert old['complete'] and sha(root/'identity.json')==old['identity_sha256']
    ident = read(root/'identity.json')
    assert ident['index_sha256']==sha(cfg['index'])
    GT = np.load(root/'targets.npy',mmap_mode='r')
    assert GT.shape==(103288,8,3) and np.isfinite(GT).all()
    splits = np.array(ident['splits'])
    ROWS = [None]*len(splits)
    refs = {}
    for sp in ('train','val'):
        items = manifest(cfg['manifests'],sp)
        rows = np.flatnonzero(splits==sp)
        for ix,r in zip(rows,items,strict=True):
            assert ident['tokens'][ix]==r['token']
            ROWS[ix] = r
        refs[sp] = sha(Path(cfg['manifests'])/f'{sp}_manifest.json')
    assert all(ROWS) and len({r['log'] for r in ROWS})==1192
    sources = {}
    for p in sorted(Path(os.environ['NUPLAN_MAPS_ROOT']).glob('*/*/map.gpkg')):
        city = p.parents[1].name
        sources[str(p)] = sha(p)
        api = Scene._build_map_api(city)
        polys = np.concatenate([api._get_vector_map_layer(layer).geometry.to_numpy() for layer in LAYERS])
        MAPS[city] = (polys,sh.STRtree(polys))
        print(city,len(polys),flush=True)
    assert len(MAPS)==4
    identity = dict(manifests=refs,map_sha256=sources,index_sha256=ident['index_sha256'],
        row_identity=old['identity_sha256'],targets_sha256=sha(root/'targets.npy'),layers=[l.name for l in LAYERS],
        shape=list(SHAPE),resolution=.25,extent=[-20,76,-36,36],offset_pixels=.5,
        shard_size=SIZE,format='float16',source=sha(__file__))
    path = ROOT/'identity.json'
    if path.exists():
        assert read(path)==identity
    else:
        save(path,identity)
    BINDING = sha(path)
    demo = smoke(args.smoke_source,items,rows,cfg['metric_index'])
    save(ROOT/'smoke.json',demo)
    print('smoke', {k:v for k,v in demo.items() if k!='tokens'},flush=True)
    if not demo['passed'] or args.smoke_only:
        return
    test = np.zeros(SHAPE,bool)
    assert np.all(edt(test)==-50) and np.all(edt(~test)==50)
    test[:,:100]=True
    assert tuple(edt(test)[0,99:101])==(.125,-.125)
    n = (len(ROWS)+SIZE-1)//SIZE
    result = []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for k,meta in enumerate(pool.map(build,range(n))):
            result.append(meta)
            if (k+1)%32==0 or k+1==n:
                print('verified',k+1,n,round(time.monotonic()-start,2),flush=True)
    flags = {key:np.concatenate([r[key] for r in result]) for key in ['valid','reverse','intrusion']}
    assert all(len(x)==103288 for x in flags.values())
    summary = {}
    for sp,keep in [('train',splits=='train'),('val',splits=='val'),('all',np.ones(len(splits),bool))]:
        summary[sp] = dict(frames=int(keep.sum()),**{k:int(a[keep].sum()) for k,a in flags.items()},
                           **{k+'_rate':float(a[keep].mean()) for k,a in flags.items()})
    passed = summary['all']['intrusion_rate']<.01 and summary['all']['valid']==103288
    result = dict(complete=True,passed=passed,binding=BINDING,frames=len(ROWS),stats=summary,
                  gt_outside_grid=sum(a['gt_outside_grid'] for a in result),workers=args.workers,
                  seconds=time.monotonic()-start,shards=[{'sha256':r['sha256'],'metadata':sha(shard_paths(k)[1])}
                                                         for k,r in enumerate(result)])
    save(ROOT/'manifest.json',result)
    print('road',summary,'passed',passed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--smoke-source',type=Path,required=True)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--smoke-only',action='store_true')
    main(p.parse_args())
