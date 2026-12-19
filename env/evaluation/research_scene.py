"""Read-only NAVSIM sensor access. No network, model, devkit or scoring dependency."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
import re

import numpy as np

from .navsim_contract import CAMERAS, LOG
from .navsim_scene_replay import actors, cameras, map_layers
from env.runtime import digest

DATA = Path(os.getenv('OPENSCENE_DATA_ROOT', '/dataset/yjy/navsim'))
EVAL = Path('eval_results/e2e')
HARD = EVAL / 'navsim_navhard_two_stage'
SYN = HARD / 'assets/navhard_two_stage'
STORE = Path(os.getenv('REPLAY_INDEX', 'work_dirs/val_replay/research'))


def relative(points, pose):
    points = np.array(points, dtype=float, copy=True)
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    points[..., :2] = (points[..., :2] - [x, y]) @ [[c, -s], [s, c]]
    if points.shape[-1] > 2:
        points[..., 2] = (points[..., 2]-h+np.pi) % (2*np.pi)-np.pi
    return points


def pose_of(frame):
    w, x, y, z = frame['ego2global_rotation']
    h = math.atan2(2*(w*z-x*y), 1-2*(y*y+z*z))
    return [*map(float, frame['ego2global_translation'][:2]), h]


def sensor_path(split, log):
    if not re.fullmatch(LOG, log):
        raise ValueError('invalid log')
    return DATA/'navsim_logs'/('trainval' if split == 'val' else 'test')/(log+'.pkl')


@lru_cache(6)
def raw_log(path, mtime):
    with path.open('rb') as f:
        rows = pickle.load(f)
    return rows, {r['token']: i for i, r in enumerate(rows)}, np.array([pose_of(r) for r in rows])


def sensor_log(split, log):
    path = sensor_path(split, log)
    return raw_log(path, path.stat().st_mtime_ns)


@lru_cache(32)
def synthetic(scene, sha):
    if not re.fullmatch('[0-9a-f]+', scene):
        raise ValueError('invalid synthetic scene')
    path = SYN/'synthetic_scene_pickles'/(scene+'.pkl')
    if digest(path) != sha:
        raise ValueError('合成输入哈希错误')
    with path.open('rb') as f:
        scene = pickle.load(f)
    frame = scene['frames'][3]
    ann = frame['annotations']
    ego = frame['ego_status']
    return dict(token=frame['token'], timestamp=frame['timestamp'], map_location=scene['scene_metadata']['map_name'],
                reference=scene['scene_metadata']['corresponding_original_scene'],
                parent=scene['scene_metadata']['corresponding_original_initial_token'],
                log_name=scene['scene_metadata']['log_name'], pose=ego['ego_pose'].tolist(),
                ego_dynamic_state=[*ego['ego_velocity'], *ego['ego_acceleration']], driving_command=ego['driving_command'],
                cams={k.upper(): dict(data_path=str(v['data_path'])) for k,v in frame['camera_dict'].items()},
                anns={('gt_'+k if k in ('boxes','names','velocity_3d') else k): v for k,v in ann.items()})


def describe(split, log, token, record=None):
    if record and record['stage'] == 2:
        f = synthetic(record['scene_id'], record['scene_sha256'])
        pose, idx, future, prev, nxt = f['pose'], 3, [], None, None
    else:
        rows, by_token, poses = sensor_log(split, log)
        idx = by_token[token]
        f, pose = rows[idx], poses[idx].tolist()
        future = relative(poses[idx+1:idx+9], pose).tolist()
        prev = rows[idx-1]['token'] if idx else None
        nxt = rows[idx+1]['token'] if idx+1 < len(rows) else None
    if f['token'] != token or f['log_name'] != log:
        raise ValueError('传感器输入错位')
    return dict(raw_index=idx, time_us=int(f['timestamp']), location=f['map_location'], pose=pose,
                ego=list(map(float, f['ego_dynamic_state'])), command=list(map(int, f['driving_command'])),
                density=len(f['anns']['gt_boxes']), expert=future, expert_valid=len(future)==8,
                raw_prev=prev, raw_next=nxt, scene_id=record.get('scene_id') if record else None,
                scene_sha256=record.get('scene_sha256') if record else None)


@lru_cache(128)
def patch(location, x, y):
    return map_layers(location, np.array([[x, y]], dtype=float))


def source(split, log, token, ctx):
    if ctx['scene_id']:
        f = synthetic(ctx['scene_id'], ctx['scene_sha256'])
        root = SYN/'sensor_blobs'
    else:
        rows, lookup, _ = sensor_log(split, log)
        f = rows[lookup[token]]
        root = DATA/'sensor_blobs'/('trainval' if split=='val' else 'test')
    if f['token'] != token or int(f['timestamp']) != ctx['time_us'] or f['log_name'] != log:
        raise ValueError('原始输入已变动')
    return f, root


def image(split, log, token, ctx, camera):
    from .val_replay_server import photo
    f, root = source(split, log, token, ctx)
    return photo(cameras(f, log)[CAMERAS.index(camera)]['path'], root)


_photos = ThreadPoolExecutor(8, thread_name_prefix='replay-camera')


def _thumbnail(path):
    from PIL import Image
    with Image.open(path) as im:
        im.draft('RGB', (384,216))
        im.thumbnail((384,216), Image.Resampling.BILINEAR)
        return im.convert('RGB')


@lru_cache(128)
def preview(split, log, token, stamp, scene, sha):
    from PIL import Image
    ctx = dict(time_us=stamp, scene_id=scene, scene_sha256=sha)
    f, root = source(split, log, token, ctx)
    sheet = Image.new('RGB',(1536,432))
    paths = [root/c['path'] for c in cameras(f,log)]
    for j,im in enumerate(_photos.map(_thumbnail, paths)):
        sheet.paste(im, (384*(j%4)+(384-im.width)//2,216*(j//4)+(216-im.height)//2))
    out = BytesIO()
    sheet.save(out,'JPEG',quality=86)
    return out.getvalue()


def timeline(rows, i):
    start = int(rows[i]['timestamp'])
    result = []
    for n in range(max(0,i-2),min(len(rows),i+10)):
        dt = int(rows[n]['timestamp'])-start
        if abs(dt-(n-i)*500000)<=120000 and rows[n]['log_name']==rows[i]['log_name']:
            result.append(dict(token=rows[n]['token'],dt=dt,index=n-i))
    return result


def render(split, log, token, ctx):
    f, _ = source(split, log, token, ctx)
    rows, lookup, poses = sensor_log(split, log)
    reference = {}
    if ctx['scene_id']:
        # A synthetic history ends at t=0. Never present a sibling branch as its future.
        start = lookup[f['reference']]
        parent = lookup[f['parent']]
        if start!=parent+8 or rows[start]['timestamp']!=f['timestamp']:
            raise ValueError('合成帧与原日志时间不一致')
        delta = relative([ctx['pose']],poses[start])[0]
        reference = dict(reference_parent=f['parent'],reference_token=f['reference'],
                         reference_delta=delta.tolist())
        window = [dict(token=token,dt=0,index=0)]
        window.extend(item for item in timeline(rows,start) if item['index']>0)
    else:
        window = timeline(rows, lookup[token])
    return dict(**ctx, **reference, cameras=cameras(f, log), actors=actors(f['anns']), window=window)


@lru_cache(32)
def tile(location, x, y):
    return dict(layers=map_layers(location,np.array([[x,y]],dtype=float),radius=125),
                origin=[x,y],location=location)


def view_map(ctx):
    x,y,_ = ctx['pose']
    return tile(ctx['location'],round(x/80)*80,round(y/80)*80)


def geometry(ctx):
    x, y, yaw = ctx['pose']
    return dict(layers=patch(ctx['location'], x, y), yaw=yaw, origin=[x, y])


def footprint(pose, length=5.176, width=2.297, offset=1.461):
    from shapely.geometry import Polygon
    x,y,h = pose
    c,s = math.cos(h),math.sin(h)
    corners = [[x+(offset+u*length/2)*c-v*width/2*s,y+(offset+u*length/2)*s+v*width/2*c]
               for u,v in [(1,1),(1,-1),(-1,-1),(-1,1)]]
    return Polygon(corners)


def geometric_events(obj,split):
    """Sampled footprint diagnostic only. No attribution of official fault, IDM or TTC events."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.prepared import prep
    ctx,arr = obj['context'],obj['arrays']
    h = ctx['pose'][2]
    c,s = math.cos(h),math.sin(h)
    roads = []
    for rings in geometry(ctx)['layers']['drivable_area']:
        parts = [np.array(r) @ [[c,-s],[s,c]] for r in rings]
        roads.append(Polygon(parts[0],parts[1:]).buffer(0))
    area = prep(unary_union(roads)) if roads else None
    obstacles = {}
    if split!='navhard':
        rows,lookup,poses = sensor_log(split,obj['log_name'])
        start = lookup[obj['token']]
        for i in range(start+1,min(start+9,len(rows))):
            t = (int(rows[i]['timestamp'])-ctx['time_us'])/1e6
            if abs(t-.5*(i-start))>.12:
                continue
            x,y,yaw = relative([poses[i]],ctx['pose'])[0]
            targets = []
            for a in actors(rows[i]['anns']):
                u,v = a['xy']
                a['xy'] = [x+u*math.cos(yaw)-v*math.sin(yaw),y+u*math.sin(yaw)+v*math.cos(yaw)]
                a['yaw'] += yaw
                targets.append(a)
            obstacles[5*(i-start)] = targets
    out = {}
    for name,points in [('prediction',arr['prediction']),('tracked',arr.get('tracked'))]:
        if not points:
            continue
        if name=='prediction' and 'traj_40' in arr:
            points = arr['traj_40'][obj['row']['selected']]
        step = 1 if len(points)>8 else 5
        rec = dict(step=step,road_samples=0,actor_samples=0)
        for i,p in enumerate(points):
            k = i*step if name=='tracked' else (i+1)*step
            body = footprint(p)
            if area and math.hypot(*p[:2])<55.5:
                rec['road_samples'] += 1
                if 'outside' not in rec and not area.covers(body):
                    rec['outside'] = dict(step=k,pose=p)
            if k in obstacles:
                rec['actor_samples'] += 1
                if 'contact' not in rec:
                    for a in obstacles[k]:
                        w,l = a['size']
                        if math.dist(a['xy'],p[:2])>5+math.hypot(w,l)/2:
                            continue
                        if body.intersects(footprint([*a['xy'],a['yaw']],l,w,0)):
                            rec['contact'] = dict(step=k,pose=p,actor=a)
                            break
        out[name] = rec
    return out
