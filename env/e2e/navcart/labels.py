"""Reconstruct V4 geometry from test labels only after visual inference."""
from .model import np, torch
from .watch import load, dump, digest
import sys
from pathlib import Path
from env.e2e.v4b_stage2 import write_arrays
from env.evaluation.research_scene import sensor_log,HARD
from env.navsim import build_road_sdf_v4 as road
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import road_distance, vehicle_distance


def rotation(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def labels(frames):
    # Same nearest-32 track cap and frame transform as build_v2a_cache.
    cur = frames[0]
    anns = cur['anns']
    a = np.asarray(anns['gt_boxes']).reshape(-1,7)
    valid = np.isfinite(a).all(-1)&(a[:,3:6]>0).all(-1)
    order = np.argsort(np.linalg.norm(a[:,:2],axis=1),kind='stable')
    tracks = [anns['track_tokens'][i] for i in order if valid[i]][:32]
    future = np.zeros((32,8,5),'f')
    good = np.zeros((32,8),bool)
    origin = road.Scene._build_ego_status(cur).ego_pose
    for t,f in enumerate(frames[1:]):
        ann = f['anns']
        lookup = {tok:j for j,tok in enumerate(ann['track_tokens'])}
        pose = road.Scene._build_ego_status(f).ego_pose
        for i,tok in enumerate(tracks):
            if tok not in lookup:
                continue
            box = np.asarray(ann['gt_boxes'][lookup[tok]])
            if np.isfinite(box).all() and (box[3:6]>0).all():
                xy = (box[:2]@rotation(pose[2]).T+pose[:2]-origin[:2])@rotation(origin[2])
                h = box[6]+pose[2]-origin[2]
                future[i,t] = [*xy,box[3],box[4],np.arctan2(np.sin(h),np.cos(h))]
                good[i,t] = True
    city = cur['map_location']
    if city not in road.MAPS:
        api = road.Scene._build_map_api(city)
        polys = np.concatenate([api._get_vector_map_layer(l).geometry.to_numpy() for l in road.LAYERS])
        road.MAPS[city] = polys,road.sh.STRtree(polys)
    sdf,ok = road.raster(city,origin)
    return dict(sdf=sdf,has_valid_map=ok,future_boxes=future,future_valid=good)


def main(root,split):
    torch.set_num_threads(2)
    if split=='navtest':
        with np.load(root/'predictions.npz') as d:
            logs = dict(zip(d['tokens'],d['logs']))
    else:
        logs = {t:r['log'] for t,r in load(HARD/'preflight/plan.json')['records'].items() if r['stage']==1}
    shards = []
    for i in range(8):
        file = root/f'rank_{i}.npz'
        assert digest(file)==load(file.with_suffix('.json'))['sha256']
        with np.load(file) as z:
            shards.append({k:z[k] for k in ('tokens','traj_20','candidates','ego')})
    pool = {k:np.concatenate([d[k] for d in shards]) for k in shards[0]}
    tokens = pool['tokens']
    order = sorted((i for i,t in enumerate(tokens) if t in logs),key=lambda i:logs[tokens[i]])
    assert len(order)==len(logs)
    margins = np.zeros((len(tokens),64,3),'f')
    mask = np.zeros_like(margins,dtype=bool)
    y = np.zeros_like(margins,dtype=bool)
    for j in range(0,len(order),16):
        ids = order[j:j+16]
        rows = []
        for i in ids:
            tok = tokens[i]
            frames,idx,_ = sensor_log(split,logs[tok])
            pos = idx[tok]
            window = frames[pos:pos+9]
            assert len(window)==9 and window[0]['token']==tok
            rows.append(labels(window))
        gt = {k:torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
        r,v = road_distance(torch.from_numpy(pool['traj_20'][ids]),gt)
        c,h,g = vehicle_distance(torch.from_numpy(pool['candidates'][ids]),gt,True)
        for ch,(d,m) in enumerate([(r,v),(c,g.unsqueeze(-2)),(h,g)]):
            minimum = d.masked_fill(~m,torch.inf).flatten(2).amin(2).numpy()
            mask[ids,:,ch] = np.isfinite(minimum)
            margins[ids,:,ch] = np.where(np.isfinite(minimum),minimum,0.)
            y[ids,:,ch] = minimum>=0
        slow = pool['ego'][ids,0]<.5
        y[ids,:,2] = y[ids,:,1] & (slow[:,None] | y[ids,:,2])
        if j%512==0:
            print('GT',split,j,len(order))
    sha = write_arrays(root/'geometry.npz',tokens=tokens,y=y,margins=margins,margin_valid=mask,
                       gt_available=np.isin(tokens,list(logs)))
    dump(root/'geometry.json',dict(sha256=sha,frames=len(order),source=digest(__file__),
                                  channels=['road','collision','headway'],invalid_fill=0))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
