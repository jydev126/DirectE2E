"""Offline, camera-only NAVSIM supervision cache. Training reads immutable arrays only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import time
import zlib
from types import SimpleNamespace
from shapely.geometry import box as query_box
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from env.navsim.data import split_config
from mmdet3d.models.fbbev.planner_head.navsim_losses import geometry, GEOMETRY
from mmdet3d.models.fbbev.planner_head.mmp_geometry import rasterize_lane_dir

ARRAYS = dict(semantics=('uint8', (128,128)), det_boxes=('float32',(48,10)),
              det_valid_mask=('bool',(48,)), future_boxes=('float32',(32,8,5)), future_valid=('bool',(32,8)),
              sdf=('float16',(288,288)), lane_dir=('int8',(2,128,128)), pseudo=('float32',(6,8,2)), pseudo_valid=('bool',(6,)),
              has_valid_map=('bool',()), sample_weight=('float32',()), e_kin=('float32',()))
MAPS = {}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); temporary.replace(path)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def polygon_mask(polygon, pose, shape, lower, resolution):
    result = np.zeros(shape, np.uint8)
    polygons = list(polygon.geoms) if polygon.geom_type == 'MultiPolygon' else [polygon]
    for poly in polygons:
        layer = np.zeros_like(result)
        for j, ring in enumerate([poly.exterior, *poly.interiors]):
            xy = (np.asarray(ring.coords)[:,:2]-pose[:2]) @ rotation(pose[2])
            pixel = np.rint((xy-lower)/resolution-.5).astype(np.int32)
            cv2.fillPoly(layer, [pixel], int(j == 0))
        result |= layer
    return result


def map_labels(frame):
    name = frame['map_location']
    if name not in MAPS:
        MAPS[name] = Scene._build_map_api(name)
    api = MAPS[name]; pose = Scene._build_ego_status(frame).ego_pose
    layers = [SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.WALKWAYS, SemanticMapLayer.CROSSWALK,
              SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    objects = api.get_proximal_map_objects(Point2D(*pose[:2]), 80., layers[1:])
    # nuPlan exposes DRIVABLE_AREA as a vector layer, not a map-object class.
    drivable = api._get_vector_map_layer(SemanticMapLayer.DRIVABLE_AREA)
    selected = drivable.sindex.query(query_box(pose[0]-80, pose[1]-80, pose[0]+80, pose[1]+80), predicate='intersects')
    objects[SemanticMapLayer.DRIVABLE_AREA] = [SimpleNamespace(polygon=p) for p in drivable.iloc[selected].geometry]
    semantics = np.zeros((4,128,128),np.uint8); road = np.zeros((288,288),np.uint8)
    lanes = []; lane_polylines = []
    for layer in layers:
        for obj in objects[layer]:
            if layer == SemanticMapLayer.DRIVABLE_AREA:
                road |= polygon_mask(obj.polygon, pose, (288,288), np.array([-20.,-36.]), .25)
                semantics[0] |= polygon_mask(obj.polygon, pose, (128,128), np.array([-16.,-32.]), .5)
            elif layer in (SemanticMapLayer.WALKWAYS, SemanticMapLayer.CROSSWALK):
                semantics[1] |= polygon_mask(obj.polygon, pose, (128,128), np.array([-16.,-32.]), .5)
            else:
                points = obj.baseline_path.discrete_path
                if not points:
                    continue
                global_xy = np.array([[p.x,p.y] for p in points])
                xy = (global_xy-pose[:2]) @ rotation(pose[2])
                theta = np.array([p.heading for p in points])-pose[2]
                lanes.extend(np.column_stack((xy,theta)))
                if layer == SemanticMapLayer.LANE:
                    lane_polylines.append(xy)
                pixel = np.rint((xy-[-16.,-32.])/.5-.5).astype(np.int32)
                cv2.polylines(semantics[2], [pixel], False, 1, 1)
    valid = bool(road.any())
    sdf = ((distance_transform_edt(road)-distance_transform_edt(1-road))*.25 if valid else np.zeros_like(road)).astype(np.float16)
    lanes_arr = np.asarray(lanes)
    lane_dir = rasterize_lane_dir(lane_polylines) if (valid and lane_polylines) else np.zeros((2, 128, 128), dtype=np.int8)
    return semantics, sdf, lane_dir, valid, lanes_arr


def category(name):
    if name in ('vehicle','car','truck','bus','trailer','construction_vehicle'): return 0
    if name == 'pedestrian': return 1
    if name in ('bicycle','motorcycle'): return 2
    if name in ('traffic_cone','barrier','generic_object','static_object','czone_sign'): return 3
    raise ValueError(f'Unknown NAVSIM annotation class {name}')


def detection_and_future(frames, semantics):
    current = frames[3]; anns = current['anns']; boxes = np.asarray(anns['gt_boxes'])
    classes = np.asarray([category(n) for n in anns['gt_names']])
    valid = np.isfinite(boxes).all(-1) & (boxes[:,3:6]>0).all(-1)
    order = np.argsort(np.linalg.norm(boxes[:,:2],axis=-1),kind='stable')
    inside = valid & (boxes[:,0]>=-16)&(boxes[:,0]<48)&(boxes[:,1]>=-32)&(boxes[:,1]<32)
    det = np.zeros((48,10),np.float32); dv = np.zeros(48,bool)
    selected = [j for j in order if inside[j]][:48]
    for i,j in enumerate(selected):
        velocity = np.asarray(anns['gt_velocity_3d'][j])[:2]
        if not np.isfinite(velocity).all():
            raise ValueError('Nonfinite detection velocity')
        det[i] = [*boxes[j,:7], *velocity, classes[j]]; dv[i] = True
    for j in np.flatnonzero(valid & (classes == 0)):
        x,y,z,l,w,h,yaw = boxes[j]
        corner = np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*[l/2,w/2]
        xy = corner @ rotation(yaw).T+[x,y]
        cv2.fillPoly(semantics[3], [np.rint((xy-[-16,-32])/.5-.5).astype(np.int32)], 1)
    future = np.zeros((32,8,5),np.float32); fv = np.zeros((32,8),bool)
    tracks = [anns['track_tokens'][j] for j in order if valid[j]][:32]
    origin = Scene._build_ego_status(current).ego_pose
    for t,frame in enumerate(frames[4:12]):
        a = frame['anns']; lookup = {token:j for j,token in enumerate(a['track_tokens'])}
        pose = Scene._build_ego_status(frame).ego_pose
        for i,token in enumerate(tracks):
            if token not in lookup: continue
            box = np.asarray(a['gt_boxes'][lookup[token]])
            if not np.isfinite(box).all() or (box[3:6]<=0).any(): continue
            xy = (box[:2] @ rotation(pose[2]).T+pose[:2]-origin[:2]) @ rotation(origin[2])
            yaw = box[6]+pose[2]-origin[2]
            future[i,t] = [*xy,box[3],box[4],np.arctan2(np.sin(yaw),np.cos(yaw))]; fv[i,t] = True
    return det,dv,future,fv


def kinematic_error(history, target):
    v = np.asarray(history[-1]['ego_dynamic_state'][:2])
    poses = [Scene._build_ego_status(f).ego_pose for f in history[-2:]]
    change = poses[1][2]-poses[0][2]
    omega = np.arctan2(np.sin(change),np.cos(change))/.5
    t = np.arange(1,9)*.5
    if abs(omega)<1e-6:
        xy = t[:,None]*v
    else:
        a,b = np.sin(omega*t)/omega,(1-np.cos(omega*t))/omega
        xy = np.stack((a*v[0]-b*v[1],b*v[0]+a*v[1]),-1)
    return float(np.linalg.norm(xy-target[:,:2],axis=-1).mean())


def select_pseudo(vocab, target, speed, labels, lanes):
    out = np.zeros((6,8,2),np.float32); flags = np.zeros(6,bool)
    if not labels['has_valid_map'] or not len(lanes): return out,flags
    delta = np.diff(vocab,axis=1,prepend=np.zeros_like(vocab[:,:1]))
    step = np.linalg.norm(delta,axis=-1); velocity = step/.5
    yaw = np.arctan2(delta[...,1],delta[...,0])
    dyaw = np.diff(yaw,axis=1,prepend=np.zeros_like(yaw[:,:1])); dyaw = np.arctan2(np.sin(dyaw),np.cos(dyaw))
    accel = np.diff(velocity,axis=1,prepend=np.full_like(velocity[:,:1],speed))/.5
    kin = ((accel>=-6)&(accel<=4)&(abs(dyaw*velocity/.5)<=4.5)).all(-1)
    _,nearest = cKDTree(lanes[:,:2]).query(vocab.reshape(-1,2))
    difference = yaw-lanes[nearest,2].reshape(1024,8)
    ddc = ((abs(np.arctan2(np.sin(difference),np.cos(difference)))<=np.pi/3)|(step<=.25)).all(-1)
    gt_dist = np.linalg.norm(np.diff(target[:,:2],axis=0,prepend=np.zeros((1,2))),axis=-1).sum()
    dist = step.sum(-1)
    progress = (dist>=.4*gt_dist)&(dist<=1.3*gt_dist) if gt_dist>2 else dist<=3
    with torch.no_grad():
        labels_t = {k:torch.as_tensor(np.asarray(v))[None] for k,v in labels.items()}
        geo = geometry(torch.from_numpy(vocab)[None],labels_t)
    distance = np.linalg.norm(vocab-target[None,:,:2],axis=-1).mean(-1)
    eligible = np.flatnonzero(kin & ddc & progress & geo['nc'][0].numpy() & geo['dac'][0].numpy() & (distance>=1))
    chosen = []
    for k in eligible[np.argsort(distance[eligible],kind='stable')]:
        if chosen and (np.linalg.norm(vocab[chosen]-vocab[k],axis=-1).mean(-1)<1.5).any(): continue
        chosen.append(k)
        if len(chosen)==6: break
    out[:len(chosen)] = vocab[chosen]; flags[:len(chosen)] = True
    return out,flags


def process_log(job):
    name, out_string, data_root, spec, token_index = job
    torch.set_num_threads(1); cv2.setNumThreads(1)
    out = Path(out_string); marker = out/'logs'/f'{name}.json'
    if marker.exists(): return json.loads(marker.read_text())
    arrays = {key:np.load(out/(key+'.npy'),mmap_mode='r+') for key in ARRAYS}
    gt = np.load(out/'targets.npy',mmap_mode='r'); vocab = np.load(out/'navtrain_vocab_1024.npy')
    loader = SceneLoader(Path(data_root)/'navsim_logs/trainval',None,SceneFilter(**dict(spec,log_names=[name])),SensorConfig.build_no_sensors())
    count = 0
    for token,frames in loader.scene_frames_dicts.items():
        i = token_index[token]
        semantics,sdf,lane_dir,has_map,lanes = map_labels(frames[3])
        det,dv,boxes,bv = detection_and_future(frames,semantics)
        labels = dict(future_boxes=boxes,future_valid=bv,sdf=sdf,has_valid_map=has_map)
        speed = np.linalg.norm(frames[3]['ego_dynamic_state'][:2])
        pseudo,pv = select_pseudo(vocab,gt[i],speed,labels,lanes)
        values = dict(labels,lane_dir=lane_dir,det_boxes=det,det_valid_mask=dv,pseudo=pseudo,pseudo_valid=pv,
                      semantics=sum(semantics[c] << c for c in range(4)))
        for key,value in values.items(): arrays[key][i] = value
        count += 1
    for array in arrays.values(): array.flush()
    result = dict(log=name,count=count); write_json(marker,result)
    return result


def process_log_lane_dir(job):
    """Incrementally rasterize lane_dir.npy onto an existing verified V2-A cache without rebuilding other arrays."""
    name, out_string, data_root, spec, token_index = job
    torch.set_num_threads(1); cv2.setNumThreads(1)
    out = Path(out_string); marker = out/'logs_lane_dir'/f'{name}.json'
    if marker.exists(): return json.loads(marker.read_text())
    lane_dir_arr = np.load(out/'lane_dir.npy', mmap_mode='r+')
    has_map_arr = np.load(out/'has_valid_map.npy', mmap_mode='r')
    loader = SceneLoader(Path(data_root)/'navsim_logs/trainval',None,SceneFilter(**dict(spec,log_names=[name])),SensorConfig.build_no_sensors())
    count = 0
    for token,frames in loader.scene_frames_dicts.items():
        i = token_index[token]
        if not bool(has_map_arr[i]):
            lane_dir_arr[i] = 0; count += 1; continue
        frame = frames[3]; mname = frame['map_location']
        if mname not in MAPS: MAPS[mname] = Scene._build_map_api(mname)
        api = MAPS[mname]; pose = Scene._build_ego_status(frame).ego_pose
        objs = api.get_proximal_map_objects(Point2D(*pose[:2]), 80., [SemanticMapLayer.LANE])[SemanticMapLayer.LANE]
        rot = rotation(pose[2]); polylines = []
        for obj in objs:
            pts = obj.baseline_path.discrete_path
            if pts:
                polylines.append((np.array([[p.x, p.y] for p in pts]) - pose[:2]) @ rot)
        lane_dir_arr[i] = rasterize_lane_dir(polylines) if polylines else 0
        count += 1
    lane_dir_arr.flush()
    result = dict(log=name, count=count); write_json(marker, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8); p.add_argument('--probe-logs',type=int,default=0)
    p.add_argument('--anchors-only',action='store_true')
    p.add_argument('--lane-dir-only',action='store_true',help='Attach lane_dir.npy onto an existing complete V2-A cache without rebuilding')
    a = p.parse_args(); torch.set_num_threads(1)
    if a.lane_dir_only:
        manifest = json.loads((a.out/'manifest.json').read_text())
        if not manifest.get('complete'): raise ValueError('Existing cache is incomplete')
        identity = json.loads((a.out/'identity.json').read_text())
        tokens = identity['tokens']; n = len(tokens)
        spec, logs = split_config()
        (a.out/'logs_lane_dir').mkdir(exist_ok=True)
        path = a.out/'lane_dir.npy'
        if not path.exists():
            np.lib.format.open_memmap(path, mode='w+', dtype='int8', shape=(n, 2, 128, 128)).flush()
        jobs = [(name, str(a.out), os.environ['OPENSCENE_DATA_ROOT'], spec, dict(zip(tokens, range(n)))) for name in sorted(logs)]
        if a.probe_logs: jobs = jobs[:a.probe_logs]
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for i, result in enumerate(pool.map(process_log_lane_dir, jobs)):
                print(json.dumps(dict(event='lane_dir_log', done=i+1, total=len(jobs), seconds=time.monotonic()-start, **result)), flush=True)
        if a.probe_logs: return
        counts = [json.loads(p.read_text())['count'] for p in (a.out/'logs_lane_dir').glob('*.json')]
        assert sum(counts) == n and len(counts) == len(logs)
        summary = dict(complete=True, frames=n, lane_width_m=3.5, min_cos=0.7071, non_intersection_lane_only=True,
                       seconds=time.monotonic()-start)
        write_json(a.out/'lane_dir_manifest.json', summary); print(json.dumps(summary), flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'logs').mkdir(exist_ok=True)
    vehicle = get_pacifica_parameters()
    assert np.allclose([vehicle.length,vehicle.width,vehicle.rear_axle_to_center],[GEOMETRY[0],GEOMETRY[1],GEOMETRY[3]])
    spec,logs = split_config()
    with sqlite3.connect(a.index.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        records = db.execute('SELECT token,split,data FROM scenes ORDER BY rowid').fetchall()
    tokens = [r[0] for r in records]; splits = [r[1] for r in records]
    assert len(tokens)==103288 and splits.count('train')==85109 and splits.count('val')==18179
    n = len(tokens); train = np.array(splits)=='train'; targets = []; errors = []
    for _,_,blob in records:
        history,gt = pickle.loads(zlib.decompress(blob)); targets.append(gt); errors.append(kinematic_error(history,gt))
    targets = np.asarray(targets,np.float32); errors = np.asarray(errors,np.float32)
    del records
    identity = dict(tokens=tokens,splits=splits,geometry=GEOMETRY,index_sha256=hashlib.sha256(a.index.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    geometry_sha256=hashlib.sha256(Path('mmdet3d/models/fbbev/planner_head/mmp_geometry.py').read_bytes()).hexdigest(),
                    loss_sha256=hashlib.sha256(Path('mmdet3d/models/fbbev/planner_head/navsim_losses.py').read_bytes()).hexdigest())
    identity = json.loads(json.dumps(identity))
    setup = a.out/'identity.json'
    if setup.exists() and json.loads(setup.read_text())!=identity: raise ValueError('Immutable cache identity drift')
    write_json(setup,identity)
    if (a.out/'manifest.json').exists():
        print('Complete immutable cache already exists'); return
    np.save(a.out/'targets.npy',targets)
    for size,name in [(64,'navtrain_anchors_64'),(1024,'navtrain_vocab_1024')]:
        path = a.out/(name+'.npy')
        if not path.exists():
            start = time.monotonic()
            km = KMeans(n_clusters=size,random_state=0,n_init=10,algorithm='lloyd').fit(targets[train,:,:2].reshape(85109,16))
            np.save(path,km.cluster_centers_.reshape(size,8,2).astype(np.float32))
            print(json.dumps(dict(event='kmeans',k=size,train=85109,seconds=time.monotonic()-start)),flush=True)
    anchors = np.load(a.out/'navtrain_anchors_64.npy')
    np.save(a.out/'navtrain_anchors_64_disp.npy',np.diff(anchors,axis=1,prepend=np.zeros_like(anchors[:,:1])))
    if a.anchors_only: return
    for name,(dtype,shape) in ARRAYS.items():
        path = a.out/(name+'.npy')
        if not path.exists(): np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=(n,*shape)).flush()
    tau = float(np.quantile(errors[train],.75))
    for name,value in [('sample_weight',np.where(train & (errors>tau),2.5,1.)),('e_kin',errors)]:
        array = np.load(a.out/(name+'.npy'),mmap_mode='r+'); array[:] = value; array.flush()
    jobs = [(name,str(a.out),os.environ['OPENSCENE_DATA_ROOT'],spec,dict(zip(tokens,range(n)))) for name in sorted(logs)]
    if a.probe_logs: jobs = jobs[:a.probe_logs]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,result in enumerate(pool.map(process_log,jobs)):
            print(json.dumps(dict(event='log',done=i+1,total=len(jobs),seconds=time.monotonic()-start,**result)),flush=True)
    if a.probe_logs: return
    counts = [json.loads(p.read_text())['count'] for p in (a.out/'logs').glob('*.json')]
    assert sum(counts)==n and len(counts)==len(logs)
    pv = np.load(a.out/'pseudo_valid.npy',mmap_mode='r'); hm = np.load(a.out/'has_valid_map.npy',mmap_mode='r')
    summary = dict(complete=True,frames=n,train=int(train.sum()),val=int((~train).sum()),seed=0,tau_kin=tau,
                   pseudo_frame_fraction=float(pv.any(-1).mean()),pseudo_mean=float(pv.sum(-1).mean()),
                   empty_map_fraction=float((~hm).mean()),identity_sha256=hashlib.sha256(setup.read_bytes()).hexdigest())
    write_json(a.out/'manifest.json',summary); print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
