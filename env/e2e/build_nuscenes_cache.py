"""Offline nuScenes planning-only supervision cache (zero detection/segmentation labels)."""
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
from mmdet3d.models.fbbev.planner_head.mmp_geometry import RADIUS, rasterize_lane_dir, safety_geometry

NUSC = None
DATA_ROOT = None
MAPS = {}


def _write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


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
        lane_arcs = {}
        for rec in nmap.lane:
            arc = nmap.arcline_path_3.get(rec['token'], [])
            if arc:
                pts = discretize_lane(arc, resolution_meters=1.0)
                lanes.extend(pts)
                lane_arcs[rec['token']] = np.asarray(pts, dtype=np.float64)[:, :2]
        for rec in nmap.lane_connector:
            arc = nmap.arcline_path_3.get(rec['token'], [])
            if arc:
                lanes.extend(discretize_lane(arc, resolution_meters=1.0))
        lanes_arr = np.asarray(lanes, dtype=np.float64)
        MAPS[loc] = (nmap, lanes_arr, cKDTree(lanes_arr[:, :2]), lane_arcs)
    return MAPS[loc]


def _drivable_sdf_and_lane_dir(info):
    nmap, _, _, lane_arcs = _get_map(info['map_location'])
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    rot2 = rot[:2, :2]
    pos = np.asarray(info['ego2global_translation'], dtype=np.float64)
    corners = np.array([[-20.0, -36.0], [-20.0, 36.0], [52.0, -36.0], [52.0, 36.0]]) @ rot2.T + pos[:2]
    patch = (*corners.min(0), *corners.max(0))
    found = nmap.get_records_in_patch(patch, ['drivable_area', 'lane'], mode='intersect')
    recs = found['drivable_area']
    road = np.zeros((288, 288), np.uint8)
    for tok in recs:
        for ptok in nmap.get('drivable_area', tok)['polygon_tokens']:
            poly = nmap.extract_polygon(ptok)
            polys = list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly]
            for p in polys:
                layer = np.zeros((288, 288), np.uint8)
                for j, ring in enumerate([p.exterior, *p.interiors]):
                    xy = (np.asarray(ring.coords)[:, :2] - pos[:2]) @ rot2
                    pix = np.rint((xy - np.array([-20.0, -36.0])) / 0.25 - 0.5).astype(np.int32)
                    cv2.fillPoly(layer, [pix], 1 if j == 0 else 0)
                road |= layer
    inside = road.astype(bool)
    has_map = bool(inside.any())
    sdf = ((distance_transform_edt(inside) - distance_transform_edt(~inside)) * 0.25 if has_map else np.zeros((288, 288))).astype(np.float16)

    # Rasterize only non-intersection LANE centerlines (excludes lane_connector) with conflict masking.
    lane_polylines = [(lane_arcs[tok] - pos[:2]) @ rot2 for tok in found['lane'] if tok in lane_arcs]
    lane_dir = rasterize_lane_dir(lane_polylines) if (has_map and lane_polylines) else np.zeros((2, 128, 128), dtype=np.int8)
    return sdf, lane_dir, has_map


def _future_boxes(info):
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
    return fboxes, fvalid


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
    _, lanes, tree, _ = _get_map(info['map_location'])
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
        sdf, lane_dir, has_map = _drivable_sdf_and_lane_dir(info)
        fboxes, fvalid = _future_boxes(info)
        if is_train:
            pseudo, pv, ekin = _select_pseudo(info, gt, valid, fboxes, fvalid, sdf, has_map, vocab)
        else:
            _, ekin = _kinematic_error(info, gt, valid)
            pseudo = np.zeros((6, 6, 2), np.float32)
            pv = np.zeros(6, dtype=bool)
        results.append((idx, fboxes, fvalid, sdf, lane_dir, pseudo, pv, has_map, ekin))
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
            future_boxes=('float32', (n, 32, 6, 5)),
            future_valid=('bool', (n, 32, 6)),
            sdf=('float16', (n, 288, 288)),
            lane_dir=('int8', (n, 2, 128, 128)),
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
                for idx, fboxes, fvalid, sdf, lane_dir, pseudo, pv, has_map, ekin in _process_chunk(job):
                    arrays['future_boxes'][idx] = fboxes
                    arrays['future_valid'][idx] = fvalid
                    arrays['sdf'][idx] = sdf
                    arrays['lane_dir'][idx] = lane_dir
                    arrays['pseudo'][idx] = pseudo
                    arrays['pseudo_valid'][idx] = pv
                    arrays['has_valid_map'][idx] = has_map
                    arrays['e_kin'][idx] = ekin
                    done += 1
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(data_root,)) as ex:
                for rows in ex.map(_process_chunk, jobs):
                    for idx, fboxes, fvalid, sdf, lane_dir, pseudo, pv, has_map, ekin in rows:
                        arrays['future_boxes'][idx] = fboxes
                        arrays['future_valid'][idx] = fvalid
                        arrays['sdf'][idx] = sdf
                        arrays['lane_dir'][idx] = lane_dir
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
