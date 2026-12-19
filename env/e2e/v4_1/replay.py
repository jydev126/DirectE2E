"""Reconstruct V4 geometry from test labels only after visual inference."""
import numpy as np
import torch
from .io import read as load, save as dump, sha as digest
import sys
from pathlib import Path
from env.navsim import build_road_sdf_v4 as road
from . import geometry as geo
from .losses import road_distance, vehicle_distance


def labels(frames):
    cur = frames[0]
    origin = road.Scene._build_ego_status(cur).ego_pose
    steps = geo.future_boxes(frames)
    future, good = geo.padded(steps, max(1, max(map(len, steps))))
    city = cur['map_location']
    if city not in road.MAPS:
        api = road.Scene._build_map_api(city)
        polys = np.concatenate([api._get_vector_map_layer(l).geometry.to_numpy() for l in road.LAYERS])
        road.MAPS[city] = polys,road.sh.STRtree(polys)
    sdf,ok = geo.raster(city,origin)
    return dict(sdf=sdf,has_valid_map=ok,future_boxes=future,future_valid=good)


def write_arrays(path, **arrays):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)
    return digest(path)


def main(root,split):
    from env.evaluation.research_scene import sensor_log, HARD
    if split not in ('navtest', 'navhard'):
        raise ValueError(split)
    if (root/'geometry.npz').exists() or (root/'geometry.json').exists():
        raise FileExistsError('Existing replay geometry must not be overwritten')
    torch.set_num_threads(2)
    if split=='navtest':
        with np.load(root/'predictions.npz') as d:
            logs = dict(zip(d['tokens'],d['logs']))
    else:
        logs = {t:r['log'] for t,r in load(HARD/'preflight/plan.json')['records'].items() if r['stage']==1}
    shards = []
    ranks = sorted(root.glob("rank_[0-9]*.npz"))
    if not ranks:
        raise FileNotFoundError(root)
    for i in range(len(ranks)):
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
    y = np.full_like(margins, -1, dtype=np.int8)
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
        capacity = max(len(r['future_boxes']) for r in rows)
        for row in rows:
            extra = capacity - len(row['future_boxes'])
            if extra:
                row['future_boxes'] = np.pad(row['future_boxes'], ((0,extra),(0,0),(0,0)))
                row['future_valid'] = np.pad(row['future_valid'], ((0,extra),(0,0)))
        gt = {k:torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
        r,v = road_distance(torch.from_numpy(pool['traj_20'][ids]),gt)
        c,h,g = vehicle_distance(torch.from_numpy(pool['candidates'][ids]),gt,True)
        for ch,(d,m) in enumerate([(r,v),(c,g.unsqueeze(-2)),(h,g)]):
            minimum = d.masked_fill(~m,torch.inf).flatten(2).amin(2).numpy()
            mask[ids,:,ch] = np.isfinite(minimum)
            margins[ids,:,ch] = np.where(np.isfinite(minimum),minimum,0.)
            y[ids,:,ch] = minimum>=0
        y[ids,:,0] = np.where(mask[ids,:,0], y[ids,:,0], -1)
        slow = pool['ego'][ids,0]<.5
        y[ids,:,2] = y[ids,:,1] & (slow[:,None] | y[ids,:,2])
        if j%512==0:
            print('GT',split,j,len(order))
    sha = write_arrays(root/'geometry.npz',tokens=tokens,y=y,margins=margins,margin_valid=mask,
                       gt_available=np.isin(tokens,list(logs)))
    dump(root/'geometry.json',dict(sha256=sha,frames=len(order),source=digest(__file__),
                                  channels=['road','collision','headway'],invalid_fill=0,unknown_label=-1,
                                  geometry=digest(geo.__file__),extent=list(geo.EXTENT),future='all_per_step'))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
