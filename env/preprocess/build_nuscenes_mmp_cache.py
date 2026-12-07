"""One-time train-only MMP labels. No map/tracking access in training workers."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion.arcline_path_utils import discretize_lane
import cv2
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry, RADIUS

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'work_dirs/fb_mmp/cache'
MAPS = {}
NUSC = None


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def load_infos(root):
    return IndexedSerializedInfos(str(root/'bev-next-nuscenes_infos_train.pkl'))


def anchors(root, out):
    infos = load_infos(root)
    assert len(infos) == 28130
    paths, complete = [], []
    for info in infos:
        paths.append(np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6])
        complete.append(np.asarray(info['gt_ego_fut_masks'])[:6].all())
    paths = np.asarray(paths, dtype=np.float32)
    x = paths[np.asarray(complete)].reshape(-1, 12)
    for n, name in [(32, 'anchors_32'), (2048, 'vocab_2048')]:
        target = out/(name+'.npy')
        if not target.exists():
            t = time.monotonic()
            km = KMeans(n_clusters=n, random_state=0, n_init=10, algorithm='lloyd').fit(x)
            np.save(target, km.cluster_centers_.reshape(n, 6, 2))
            print('KMEANS', n, 'complete samples', len(x), 'seconds', time.monotonic()-t, flush=True)
        if n == 32:
            cumulative = np.load(target)
            np.save(out/'anchors_32_disp.npy', np.diff(cumulative, axis=1, prepend=np.zeros_like(cumulative[:, :1])))
    return paths, np.asarray(complete)


def init_worker(root):
    global NUSC, MAPS
    torch.set_num_threads(1)
    NUSC = NuScenes(version='v1.0-trainval', dataroot=str(root), verbose=False)
    for location in ['boston-seaport', 'singapore-hollandvillage', 'singapore-onenorth', 'singapore-queenstown']:
        m = NuScenesMap(dataroot=str(root), map_name=location)
        lanes = []
        for record in m.lane+m.lane_connector:
            arc = m.arcline_path_3.get(record['token'], [])
            if arc:
                lanes.extend(discretize_lane(arc, resolution_meters=1.))
        lanes = np.asarray(lanes)
        MAPS[location] = (m, lanes, cKDTree(lanes[:, :2]))


def raster(info):
    m, lanes, tree = MAPS[info['map_location']]
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    pos = np.asarray(info['ego2global_translation'])
    # Query a bounding rectangle then transform raw polygon rings to local cells.
    corners = np.array([[-20., -36.], [-20., 36.], [52., -36.], [52., 36.]]) @ rot[:2, :2].T+pos[:2]
    records = m.get_records_in_patch((*corners.min(0), *corners.max(0)), ['drivable_area'], mode='intersect')['drivable_area']
    mask = np.zeros((288, 288), np.uint8)
    for token in records:
        for poly_token in m.get('drivable_area', token)['polygon_tokens']:
            polygon = m.extract_polygon(poly_token)
            layer = np.zeros_like(mask)
            rings = [polygon.exterior, *polygon.interiors]
            for j, ring in enumerate(rings):
                xy = (np.asarray(ring.coords)[:, :2]-pos[:2]) @ rot[:2, :2]
                pix = np.rint((xy-[-20., -36.])/.25-.5).astype(np.int32)
                cv2.fillPoly(layer, [pix], 1 if j == 0 else 0)
            mask |= layer
    inside = mask.astype(bool)
    sdf = (distance_transform_edt(inside)-distance_transform_edt(~inside))*.25 if inside.any() else np.zeros_like(mask, dtype=np.float32)
    return sdf.astype(np.float32), bool(inside.any())


def future_boxes(info):
    sample = NUSC.get('sample', info['token'])
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    pos = np.asarray(info['ego2global_translation'])
    actors = [NUSC.get('sample_annotation', token) for token in sample['anns']]
    actors = [a for a in actors if a['category_name'].startswith('vehicle.')]
    actors.sort(key=lambda a: np.linalg.norm(np.asarray(a['translation'])[:2]-pos[:2]))
    boxes, valid = np.zeros((32, 6, 5), np.float32), np.zeros((32, 6), bool)
    steps, next_token = {}, sample['next']
    for t in range(6):
        if not next_token:
            break
        steps[next_token] = t
        next_token = NUSC.get('sample', next_token)['next']
    for j, actor in enumerate(actors[:32]):
        token = actor['next']
        while token:
            a = NUSC.get('sample_annotation', token)
            assert a['instance_token'] == actor['instance_token']
            if a['sample_token'] not in steps:
                break
            t = steps[a['sample_token']]
            center = rot.T @ (np.asarray(a['translation'])-pos)
            direction = rot.T @ Quaternion(a['rotation']).rotation_matrix[:, 0]
            boxes[j, t] = [*center[:2], a['size'][1], a['size'][0], np.arctan2(direction[1], direction[0])]
            valid[j, t] = True
            token = a['next']
    return boxes, valid


def kinematics(info, gt, valid):
    speed = float(info['gt_ego_lcf_feat'][7])
    omega = float(info['gt_ego_lcf_feat'][4])
    omega = np.arctan2(np.sin(omega*.5), np.cos(omega*.5))/.5
    ts = np.arange(1, 7)*.5
    if abs(omega) < 1e-6:
        prediction = np.stack((speed*ts, np.zeros(6)), -1)
    else:
        prediction = np.stack((speed*np.sin(omega*ts)/omega, speed*(1-np.cos(omega*ts))/omega), -1)
    err = float((np.linalg.norm(prediction-gt, axis=-1)*valid).sum()/max(valid.sum(), 1))
    return speed, omega, err


def select_pseudo(info, gt, valid, boxes, box_valid, sdf, has_map, vocab):
    result = np.zeros((6, 6, 2), np.float32)
    flags = np.zeros(6, bool)
    speed, omega, ekin = kinematics(info, gt, valid)
    if not has_map or not valid.all():
        return result, flags, ekin
    delta = np.diff(vocab, axis=1, prepend=np.zeros_like(vocab[:, :1]))
    step = np.linalg.norm(delta, axis=-1)
    v = step/.5
    theta = np.arctan2(delta[..., 1], delta[..., 0])
    theta = np.where(step > 1e-4, theta, 0.)
    dtheta = np.diff(theta, axis=-1, prepend=np.zeros_like(theta[:, :1]))
    dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
    acceleration = np.diff(v, axis=-1, prepend=np.full_like(v[:, :1], speed))/.5
    kin = ((acceleration >= -6.) & (acceleration <= 4.) & (np.abs(dtheta*v/.5) <= 4.5)).all(-1)
    gt_distance = np.linalg.norm(np.diff(gt, axis=0, prepend=np.zeros_like(gt[:1])), axis=-1).sum()
    distance = step.sum(-1)
    progress = ((distance >= .4*gt_distance) & (distance <= 1.3*gt_distance)) if gt_distance > 2 else distance <= 3.
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    pos = np.asarray(info['ego2global_translation'])
    _, lanes, tree = MAPS[info['map_location']]
    global_xy = vocab @ rot[:2, :2].T+pos[:2]
    _, ix = tree.query(global_xy.reshape(-1, 2))
    lane_yaw = lanes[ix, 2].reshape(2048, 6)-np.arctan2(rot[1, 0], rot[0, 0])
    difference = np.arctan2(np.sin(theta-lane_yaw), np.cos(theta-lane_yaw))
    ddc = ((np.abs(difference) <= np.pi/3) | (step <= .25)).all(-1)
    # All 2048 modes scored together; online and offline share exact safety geometry.
    with torch.no_grad():
        geo = safety_geometry(torch.from_numpy(vocab)[None], torch.from_numpy(valid)[None],
                              torch.from_numpy(boxes)[None], torch.from_numpy(box_valid)[None],
                              torch.from_numpy(sdf)[None], torch.tensor([has_map]), exempt_stopped=True)
    nc, dac = geo['nc'][0].numpy(), geo['dac'][0].numpy()
    expert_distance = np.linalg.norm(vocab-gt, axis=-1).mean(-1)
    margin = np.minimum(geo['min_clearance'][0].numpy(), geo['min_sdf'][0].numpy()-RADIUS)
    # Expert distance primary, geometric margin tie-breaker; no threshold tuning.
    eligible = np.flatnonzero(kin & progress & ddc & nc & dac & (expert_distance >= 1.))
    order = eligible[np.lexsort((-margin[eligible], expert_distance[eligible]))]
    chosen = []
    for k in order:
        if chosen and (np.linalg.norm(vocab[chosen]-vocab[k], axis=-1).mean(-1) < 1.5).any():
            continue
        chosen.append(int(k))
        if len(chosen) == 6:
            break
    assert (kin & progress & ddc & nc & dac)[chosen].all()
    result[:len(chosen)] = vocab[chosen]
    flags[:len(chosen)] = True
    return result, flags, ekin


def process_scene(job):
    root, out, indexes = job
    infos = load_infos(root)
    vocab = np.load(out/'vocab_2048.npy')
    sdf_store = np.memmap(out/'train_drivable_sdf.dat', mode='r+', dtype=np.float16, shape=(28130, 288, 288))
    rows = []
    for i in indexes:
        info = infos[i]
        gt = np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6].astype(np.float32)
        valid = np.asarray(info['gt_ego_fut_masks'])[:6].astype(bool)
        sdf, has_map = raster(info)
        sdf_store[i] = sdf
        sdf = np.asarray(sdf_store[i], dtype=np.float32)  # score the exact float16 cache read by training
        boxes, box_valid = future_boxes(info)
        pseudo, pv, ekin = select_pseudo(info, gt, valid, boxes, box_valid, sdf, has_map, vocab)
        rows.append((i, boxes, box_valid, pseudo, pv, ekin, has_map))
    sdf_store.flush()
    return rows


def overlays(root, out, pseudo, pv, boxes, box_valid, has_map):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    infos = load_infos(root)
    sdf = np.memmap(out/'train_drivable_sdf.dat', mode='r', dtype=np.float16, shape=(28130, 288, 288))
    eligible = [i for i in range(len(infos)) if pv[i].any() and box_valid[i].any()]
    rng = np.random.default_rng(0)
    # Following/turning frames with actual extra modes, selected reproducibly.
    turning = [i for i in eligible if abs(np.cumsum(infos[i]['gt_ego_fut_trajs'], axis=0)[5, 1]) >= 2]
    following = [i for i in eligible if ((boxes[i, :, 0, 0] > 0) & (boxes[i, :, 0, 0] < 30) & (np.abs(boxes[i, :, 0, 1]) < 3) & box_valid[i, :, 0]).any()]
    chosen = list(rng.choice(turning, min(3, len(turning)), replace=False))
    pool = [i for i in following if i not in chosen]
    chosen += list(rng.choice(pool, min(5-len(chosen), len(pool)), replace=False))
    if len(chosen) < 5:
        pool = [i for i in eligible if i not in chosen]
        chosen += list(rng.choice(pool, 5-len(chosen), replace=False))
    target = ROOT/'figure/fb_mmp'
    target.mkdir(parents=True, exist_ok=True)
    for i in chosen:
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.imshow(sdf[i] >= 0, extent=(-20, 52, -36, 36), origin='lower', cmap='Greys', alpha=.25)
        for a, t in np.argwhere(box_valid[i]):
            x, y, length, width, yaw = boxes[i, a, t]
            corner = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])*[length/2, width/2]
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            ax.add_patch(Polygon(corner @ rot.T+[x, y], fill=False, color='tab:red', alpha=.3))
        gt = np.cumsum(infos[i]['gt_ego_fut_trajs'], axis=0)[:6]
        ax.plot(*np.concatenate((np.zeros((1, 2)), gt)).T, 'k-o', label='Expert')
        for j in np.flatnonzero(pv[i]):
            ax.plot(*np.concatenate((np.zeros((1, 2)), pseudo[i, j])).T, '-o', label=f'Pseudo {j+1}')
        ax.set(xlim=(-20, 52), ylim=(-36, 36), xlabel='x forward (m)', ylabel='y left (m)',
               title=f'{infos[i]["scene_name"]} / {i}')
        ax.set_aspect('equal'); ax.legend(); fig.tight_layout()
        fig.savefig(target/f'cache_{i}.png', dpi=130); plt.close(fig)
    return [int(i) for i in chosen]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT/'data/nuscenes')
    p.add_argument('--out', type=Path, default=CACHE)
    p.add_argument('--anchors-only', action='store_true', help='Create the gate-1 model initialization before full cache generation')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if (a.out/'manifest.json').exists():
        raise FileExistsError('Completed cache is immutable; use its existing results')
    paths, complete = anchors(a.data_root, a.out)
    if a.anchors_only:
        return
    infos = load_infos(a.data_root)
    tokens, scenes = [], {}
    for i, info in enumerate(infos):
        tokens.append(info['token']); scenes.setdefault(info['scene_token'], []).append(i)
    n = len(infos)
    np.memmap(a.out/'train_drivable_sdf.dat', mode='w+', dtype=np.float16, shape=(n, 288, 288)).flush()
    boxes, bv = np.zeros((n, 32, 6, 5), np.float32), np.zeros((n, 32, 6), bool)
    pseudo, pv = np.zeros((n, 6, 6, 2), np.float32), np.zeros((n, 6), bool)
    ekin, has_map = np.zeros(n), np.zeros(n, bool)
    jobs = [(a.data_root, a.out, indexes) for indexes in scenes.values()]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=8, initializer=init_worker, initargs=(a.data_root,)) as pool:
        for j, rows in enumerate(pool.map(process_scene, jobs), 1):
            for i, box, valid, ps, mask, err, hm in rows:
                boxes[i], bv[i], pseudo[i], pv[i], ekin[i], has_map[i] = box, valid, ps, mask, err, hm
            print('SCENES', j, len(jobs), 'seconds', time.monotonic()-start, flush=True)
    tau = float(np.quantile(ekin, .75))
    weight = np.where(ekin >= tau, 3., 1.).astype(np.float32)
    torch.save(dict(boxes=torch.from_numpy(boxes), valid_mask=torch.from_numpy(bv)), a.out/'train_future_obbs.pt')
    torch.save(dict(pseudo_trajs=torch.from_numpy(pseudo), pseudo_valid=torch.from_numpy(pv),
                    e_kin=torch.from_numpy(ekin), tau_kin=tau, sample_weight=torch.from_numpy(weight),
                    has_valid_map=torch.from_numpy(has_map)), a.out/'train_pseudo_gt.pt')
    selected = overlays(a.data_root, a.out, pseudo, pv, boxes, bv, has_map)
    manifest = dict(complete=True, frames=n, tokens=tokens, seed=0, tau_kin=tau,
                    pseudo_frame_fraction=float(pv.any(-1).mean()), pseudo_mean=float(pv.sum(-1).mean()),
                    empty_map_fraction=float((~has_map).mean()), overlay_indexes=selected,
                    complete_future_count=int(complete.sum()), seconds=time.monotonic()-start,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    geometry_sha256=hashlib.sha256((ROOT/'mmdet3d/models/fbbev/planner_head/mmp_geometry.py').read_bytes()).hexdigest())
    atomic_json(a.out/'manifest.json', manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k != 'tokens'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
