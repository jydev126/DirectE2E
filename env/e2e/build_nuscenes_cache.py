"""Offline ego-frame nuScenes supervision cache for configs/e2e/nuscenes_base.json."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from nuscenes.map_expansion.arcline_path_utils import discretize_lane
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
import torch

from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.mmp_geometry import RADIUS, safety_geometry

NUSC = None
DATA_ROOT = None
MAPS = {}


def _write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def _category(name):
    if name in ('car', 'truck', 'bus', 'trailer', 'construction_vehicle',
                'vehicle.emergency.ambulance', 'vehicle.emergency.police'):
        return 0
    if name in ('pedestrian', 'human.pedestrian.personal_mobility', 'human.pedestrian.stroller'):
        return 1
    if name in ('bicycle', 'motorcycle'):
        return 2
    return 3


def _rotation2d(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _init_worker(data_root):
    global NUSC, DATA_ROOT, MAPS
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    DATA_ROOT = str(data_root)
    NUSC = NuScenes(version='v1.0-trainval', dataroot=DATA_ROOT, verbose=False)
    MAPS = {}


def _get_map(loc):
    if loc not in MAPS:
        nmap = NuScenesMap(dataroot=DATA_ROOT, map_name=loc)
        lanes = []
        for rec in nmap.lane + nmap.lane_connector:
            arc = nmap.arcline_path_3.get(rec['token'], [])
            if arc:
                lanes.extend(discretize_lane(arc, resolution_meters=1.0))
        lanes_arr = np.asarray(lanes, dtype=np.float64)
        MAPS[loc] = (nmap, lanes_arr, cKDTree(lanes_arr[:, :2]))
    return MAPS[loc]


def _raster_polygon(poly, pos, rot2, shape, lower, res):
    out = np.zeros(shape, np.uint8)
    polys = list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly]
    for p in polys:
        layer = np.zeros(shape, np.uint8)
        for j, ring in enumerate([p.exterior, *p.interiors]):
            xy = (np.asarray(ring.coords)[:, :2] - pos[:2]) @ rot2
            pix = np.rint((xy - lower) / res - 0.5).astype(np.int32)
            cv2.fillPoly(layer, [pix], 1 if j == 0 else 0)
        out |= layer
    return out


def _map_labels(info):
    nmap, _, _ = _get_map(info['map_location'])
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    rot2 = rot[:2, :2]
    pos = np.asarray(info['ego2global_translation'], dtype=np.float64)
    corners = np.array([[-20.0, -36.0], [-20.0, 36.0], [52.0, -36.0], [52.0, 36.0]]) @ rot2.T + pos[:2]
    patch = (*corners.min(0), *corners.max(0))
    recs = nmap.get_records_in_patch(
        patch, ['drivable_area', 'walkway', 'ped_crossing', 'lane', 'lane_connector'], mode='intersect'
    )

    road = np.zeros((288, 288), np.uint8)
    sem = np.zeros((4, 128, 128), np.uint8)
    for tok in recs['drivable_area']:
        for ptok in nmap.get('drivable_area', tok)['polygon_tokens']:
            poly = nmap.extract_polygon(ptok)
            road |= _raster_polygon(poly, pos, rot2, (288, 288), np.array([-20.0, -36.0]), 0.25)
            sem[0] |= _raster_polygon(poly, pos, rot2, (128, 128), np.array([-16.0, -32.0]), 0.5)
    for layer_name in ('walkway', 'ped_crossing'):
        for tok in recs[layer_name]:
            poly = nmap.extract_polygon(nmap.get(layer_name, tok)['polygon_token'])
            sem[1] |= _raster_polygon(poly, pos, rot2, (128, 128), np.array([-16.0, -32.0]), 0.5)
    for layer_name in ('lane', 'lane_connector'):
        for tok in recs[layer_name]:
            arc = nmap.arcline_path_3.get(tok, [])
            if not arc:
                continue
            pts = np.asarray(discretize_lane(arc, resolution_meters=1.0))[:, :2]
            xy = (pts - pos[:2]) @ rot2
            pix = np.rint((xy - np.array([-16.0, -32.0])) / 0.5 - 0.5).astype(np.int32)
            cv2.polylines(sem[2], [pix], False, 1, 1)

    inside = road.astype(bool)
    has_map = bool(inside.any())
    sdf = ((distance_transform_edt(inside) - distance_transform_edt(~inside)) * 0.25 if has_map else np.zeros((288, 288))).astype(np.float16)
    return sem, sdf, has_map


def _det_and_future(info, sem):
    r_l2e = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    t_l2e = np.asarray(info['lidar2ego_translation'], dtype=np.float64)
    l2e_yaw = float(np.arctan2(r_l2e[1, 0], r_l2e[0, 0]))

    boxes_lid = np.asarray(info['gt_boxes'], dtype=np.float64)
    vels_lid = np.asarray(info['gt_velocity'], dtype=np.float64)
    names = list(info['gt_names'])

    det = np.zeros((48, 10), np.float32)
    dv = np.zeros(48, dtype=bool)
    if len(boxes_lid):
        xyz_ego = boxes_lid[:, :3] @ r_l2e.T + t_l2e
        lwh = boxes_lid[:, 3:6]
        yaw_ego = boxes_lid[:, 6] + l2e_yaw
        yaw_ego = np.arctan2(np.sin(yaw_ego), np.cos(yaw_ego))
        v3 = np.zeros((len(boxes_lid), 3), dtype=np.float64)
        v_finite = np.isfinite(vels_lid).all(-1)
        v3[v_finite, :2] = vels_lid[v_finite]
        v_ego = (v3 @ r_l2e.T)[:, :2]
        cls = np.asarray([_category(n) for n in names], dtype=np.int64)

        valid = np.isfinite(xyz_ego).all(-1) & np.isfinite(lwh).all(-1) & (lwh > 0).all(-1)
        inside = valid & (xyz_ego[:, 0] >= -16.0) & (xyz_ego[:, 0] < 48.0) & (xyz_ego[:, 1] >= -32.0) & (xyz_ego[:, 1] < 32.0)
        order = np.argsort(np.linalg.norm(xyz_ego[:, :2], axis=-1), kind='stable')
        chosen = [j for j in order if inside[j]][:48]
        for i, j in enumerate(chosen):
            det[i] = [*xyz_ego[j], *lwh[j], yaw_ego[j], *v_ego[j], cls[j]]
            dv[i] = True
        for j in np.flatnonzero(valid & (cls == 0)):
            x, y = xyz_ego[j, :2]
            l, w = lwh[j, 0], lwh[j, 1]
            corner = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=np.float64) * [l / 2.0, w / 2.0]
            xy = corner @ _rotation2d(yaw_ego[j]).T + [x, y]
            cv2.fillPoly(sem[3], [np.rint((xy - np.array([-16.0, -32.0])) / 0.5 - 0.5).astype(np.int32)], 1)

    sample = NUSC.get('sample', info['token'])
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    pos = np.asarray(info['ego2global_translation'], dtype=np.float64)
    actors = [NUSC.get('sample_annotation', tok) for tok in sample['anns']]
    actors = [a for a in actors if a['category_name'].startswith('vehicle.')]
    actors.sort(key=lambda a: np.linalg.norm(np.asarray(a['translation'])[:2] - pos[:2]))
    fboxes = np.zeros((32, 6, 5), np.float32)
    fvalid = np.zeros((32, 6), dtype=bool)
    steps, nxt = {}, sample['next']
    for t in range(6):
        if not nxt:
            break
        steps[nxt] = t
        nxt = NUSC.get('sample', nxt)['next']
    for j, actor in enumerate(actors[:32]):
        tok = actor['next']
        while tok:
            a = NUSC.get('sample_annotation', tok)
            if a['sample_token'] not in steps:
                break
            t = steps[a['sample_token']]
            center = rot.T @ (np.asarray(a['translation'], dtype=np.float64) - pos)
            direction = rot.T @ Quaternion(a['rotation']).rotation_matrix[:, 0]
            fboxes[j, t] = [center[0], center[1], a['size'][1], a['size'][0], np.arctan2(direction[1], direction[0])]
            fvalid[j, t] = True
            tok = a['next']
    return det, dv, fboxes, fvalid


def _kinematic_error(info, gt, valid):
    speed = float(info['gt_ego_lcf_feat'][7])
    omega = float(info['gt_ego_lcf_feat'][4])
    omega = float(np.arctan2(np.sin(omega * 0.5), np.cos(omega * 0.5)) / 0.5)
    ts = np.arange(1, 7) * 0.5
    if abs(omega) < 1e-6:
        pred = np.stack((speed * ts, np.zeros(6)), -1)
    else:
        pred = np.stack((speed * np.sin(omega * ts) / omega, speed * (1.0 - np.cos(omega * ts)) / omega), -1)
    err = float((np.linalg.norm(pred - gt, axis=-1) * valid).sum() / max(int(valid.sum()), 1))
    return speed, err


def _select_pseudo(info, gt, valid, fboxes, fvalid, sdf, has_map, vocab):
    out = np.zeros((6, 6, 2), np.float32)
    flags = np.zeros(6, dtype=bool)
    speed, ekin = _kinematic_error(info, gt, valid)
    if not has_map or not valid.all():
        return out, flags, ekin
    delta = np.diff(vocab, axis=1, prepend=np.zeros_like(vocab[:, :1]))
    step = np.linalg.norm(delta, axis=-1)
    v = step / 0.5
    theta = np.where(step > 1e-4, np.arctan2(delta[..., 1], delta[..., 0]), 0.0)
    dtheta = np.diff(theta, axis=-1, prepend=np.zeros_like(theta[:, :1]))
    dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
    accel = np.diff(v, axis=-1, prepend=np.full_like(v[:, :1], speed)) / 0.5
    kin = ((accel >= -6.0) & (accel <= 4.0) & (np.abs(dtheta * v / 0.5) <= 4.5)).all(-1)

    gt_dist = float(np.linalg.norm(np.diff(gt, axis=0, prepend=np.zeros_like(gt[:1])), axis=-1).sum())
    dist = step.sum(-1)
    prog = ((dist >= 0.4 * gt_dist) & (dist <= 1.3 * gt_dist)) if gt_dist > 2.0 else (dist <= 3.0)

    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    pos = np.asarray(info['ego2global_translation'], dtype=np.float64)
    _, lanes, tree = _get_map(info['map_location'])
    global_xy = vocab @ rot[:2, :2].T + pos[:2]
    _, ix = tree.query(global_xy.reshape(-1, 2))
    lane_yaw = lanes[ix, 2].reshape(len(vocab), 6) - np.arctan2(rot[1, 0], rot[0, 0])
    diff = np.arctan2(np.sin(theta - lane_yaw), np.cos(theta - lane_yaw))
    ddc = ((np.abs(diff) <= np.pi / 3.0) | (step <= 0.25)).all(-1)

    with torch.no_grad():
        geo = safety_geometry(
            torch.from_numpy(vocab)[None],
            torch.from_numpy(valid)[None],
            torch.from_numpy(fboxes)[None],
            torch.from_numpy(fvalid)[None],
            torch.from_numpy(sdf.astype(np.float32))[None],
            torch.tensor([has_map]),
            exempt_stopped=True,
        )
    nc, dac = geo['nc'][0].numpy(), geo['dac'][0].numpy()
    exp_dist = np.linalg.norm(vocab - gt, axis=-1).mean(-1)
    margin = np.minimum(geo['min_clearance'][0].numpy(), geo['min_sdf'][0].numpy() - RADIUS)
    eligible = np.flatnonzero(kin & prog & ddc & nc & dac & (exp_dist >= 1.0))
    order = eligible[np.lexsort((-margin[eligible], exp_dist[eligible]))]
    chosen = []
    for k in order:
        if chosen and (np.linalg.norm(vocab[chosen] - vocab[k], axis=-1).mean(-1) < 1.5).any():
            continue
        chosen.append(int(k))
        if len(chosen) == 6:
            break
    if chosen:
        out[: len(chosen)] = vocab[chosen]
        flags[: len(chosen)] = True
    return out, flags, ekin


def _process_chunk(job):
    data_root, split_name, indices, vocab, is_train = job
    infos = IndexedSerializedInfos(str(Path(data_root) / f'bev-next-nuscenes_infos_{split_name}.pkl'))
    results = []
    for idx in indices:
        info = infos[idx]
        gt = np.cumsum(np.asarray(info['gt_ego_fut_trajs'], dtype=np.float32), axis=0)[:6]
        valid = np.asarray(info['gt_ego_fut_masks'])[:6].astype(bool)
        sem, sdf, has_map = _map_labels(info)
        det, dv, fboxes, fvalid = _det_and_future(info, sem)
        packed = (sem[0] | (sem[1] << 1) | (sem[2] << 2) | (sem[3] << 3)).astype(np.uint8)
        if is_train:
            pseudo, pv, ekin = _select_pseudo(info, gt, valid, fboxes, fvalid, sdf, has_map, vocab)
        else:
            _, ekin = _kinematic_error(info, gt, valid)
            pseudo = np.zeros((6, 6, 2), np.float32)
            pv = np.zeros(6, dtype=bool)
        results.append((idx, packed, det, dv, fboxes, fvalid, sdf, pseudo, pv, has_map, ekin))
    return results


def build_cache(data_root, out_dir, workers=16, limit=0):
    t0 = time.perf_counter()
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_infos = IndexedSerializedInfos(str(data_root / 'bev-next-nuscenes_infos_train.pkl'))
    val_infos = IndexedSerializedInfos(str(data_root / 'bev-next-nuscenes_infos_val.pkl'))
    n_train = min(limit, len(train_infos)) if limit > 0 else len(train_infos)
    n_val = min(limit, len(val_infos)) if limit > 0 else len(val_infos)

    complete_paths = []
    for i in range(n_train):
        x = train_infos[i]
        if np.asarray(x['gt_ego_fut_masks'])[:6].all():
            complete_paths.append(np.cumsum(np.asarray(x['gt_ego_fut_trajs'], dtype=np.float32), axis=0)[:6])
    x_km = np.asarray(complete_paths, dtype=np.float32).reshape(-1, 12)
    km64 = KMeans(n_clusters=64, random_state=0, n_init=10, algorithm='lloyd').fit(
        x_km if len(x_km) >= 64 else np.repeat(x_km, (64 // max(len(x_km), 1)) + 1, axis=0)
    )
    anchors64 = km64.cluster_centers_.reshape(64, 6, 2).astype(np.float32)
    anchors64_disp = np.diff(anchors64, axis=1, prepend=np.zeros_like(anchors64[:, :1])).astype(np.float32)
    np.save(out_dir / 'anchors_64.npy', anchors64)
    np.save(out_dir / 'anchors_64_disp.npy', anchors64_disp)

    n_vocab = min(1024, len(x_km))
    km_v = KMeans(n_clusters=n_vocab, random_state=0, n_init=10, algorithm='lloyd').fit(x_km)
    vocab = km_v.cluster_centers_.reshape(n_vocab, 6, 2).astype(np.float32)
    np.save(out_dir / 'vocab_1024.npy', vocab)
    print(f'KMeans done on {len(x_km)} complete train paths (anchors=64, vocab={n_vocab})', flush=True)

    summary = dict(complete_train_paths=len(x_km), anchors=64, vocab=n_vocab, limit=limit, splits={})
    for split_name, infos, n in (('train', train_infos, n_train), ('val', val_infos, n_val)):
        sdir = out_dir / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        specs = dict(
            semantics=('uint8', (n, 128, 128)),
            det_boxes=('float32', (n, 48, 10)),
            det_valid_mask=('bool', (n, 48)),
            future_boxes=('float32', (n, 32, 6, 5)),
            future_valid=('bool', (n, 32, 6)),
            sdf=('float16', (n, 288, 288)),
            pseudo=('float32', (n, 6, 6, 2)),
            pseudo_valid=('bool', (n, 6)),
            has_valid_map=('bool', (n,)),
            sample_weight=('float32', (n,)),
            e_kin=('float32', (n,)),
        )
        arrays = {k: np.lib.format.open_memmap(sdir / f'{k}.npy', mode='w+', dtype=dt, shape=sh) for k, (dt, sh) in specs.items()}

        chunk_size = max(1, min(64, n // max(workers * 4, 1)))
        jobs = [(str(data_root), split_name, list(range(s, min(n, s + chunk_size))), vocab, split_name == 'train') for s in range(0, n, chunk_size)]
        done = 0
        if workers <= 1:
            _init_worker(data_root)
            for job in jobs:
                for idx, packed, det, dv, fboxes, fvalid, sdf, pseudo, pv, has_map, ekin in _process_chunk(job):
                    arrays['semantics'][idx] = packed
                    arrays['det_boxes'][idx] = det
                    arrays['det_valid_mask'][idx] = dv
                    arrays['future_boxes'][idx] = fboxes
                    arrays['future_valid'][idx] = fvalid
                    arrays['sdf'][idx] = sdf
                    arrays['pseudo'][idx] = pseudo
                    arrays['pseudo_valid'][idx] = pv
                    arrays['has_valid_map'][idx] = has_map
                    arrays['e_kin'][idx] = ekin
                    done += 1
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(data_root,)) as ex:
                for rows in ex.map(_process_chunk, jobs):
                    for idx, packed, det, dv, fboxes, fvalid, sdf, pseudo, pv, has_map, ekin in rows:
                        arrays['semantics'][idx] = packed
                        arrays['det_boxes'][idx] = det
                        arrays['det_valid_mask'][idx] = dv
                        arrays['future_boxes'][idx] = fboxes
                        arrays['future_valid'][idx] = fvalid
                        arrays['sdf'][idx] = sdf
                        arrays['pseudo'][idx] = pseudo
                        arrays['pseudo_valid'][idx] = pv
                        arrays['has_valid_map'][idx] = has_map
                        arrays['e_kin'][idx] = ekin
                        done += 1
                    if done % 2000 < chunk_size or done == n:
                        print(f'[{split_name}] {done}/{n} cached ({time.perf_counter()-t0:.1f}s)', flush=True)

        ek = np.asarray(arrays['e_kin'])
        if split_name == 'train':
            tau_kin = float(np.quantile(ek, 0.75))
            sw = np.where(ek >= tau_kin, 2.5, 1.0).astype(np.float32)
        else:
            tau_kin = 0.0
            sw = np.ones(n, dtype=np.float32)
        arrays['sample_weight'][:] = sw
        for arr in arrays.values():
            arr.flush()

        tokens = [str(infos.tokens[i]) for i in range(n)]
        (sdir / 'tokens.json').write_text(json.dumps(tokens) + '\n')
        pv_arr = np.asarray(arrays['pseudo_valid'])
        summary['splits'][split_name] = dict(
            samples=n,
            tau_kin=tau_kin,
            high_weight_samples=int((sw > 1.5).sum()),
            valid_map_rate=float(np.asarray(arrays['has_valid_map']).mean()),
            det_boxes_total=int(np.asarray(arrays['det_valid_mask']).sum()),
            future_steps_total=int(np.asarray(arrays['future_valid']).sum()),
            pseudo_frame_rate=float(pv_arr.any(-1).mean()),
            pseudo_mean_per_frame=float(pv_arr.sum(-1).mean()),
            tokens_sha256=hashlib.sha256((sdir / 'tokens.json').read_bytes()).hexdigest(),
        )

    summary['seconds'] = time.perf_counter() - t0
    _write_json(out_dir / 'identity.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--limit', type=int, default=0, help='Optional cap per split for smoke verification')
    a = p.parse_args()
    build_cache(a.data_root, a.out, workers=a.workers, limit=a.limit)


if __name__ == '__main__':
    main()
