"""nuScenes final-EMA MAEA-style attribution at the planning head's BEV input.

Each target is a command-selected cumulative waypoint in ego x or y. Pool
Grad×Input over channels before averaging waypoints to avoid sign cancellation.
Replay each selected scene from its start. Optionally verify predictions
against a saved canonical final-EMA run. The default sample is balanced by GT maneuver.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
import numpy as np
from pyquaternion import Quaternion
import torch
from mmcv.parallel import collate, scatter
from torch.utils.data import DataLoader, Subset

from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.pipelines.loading import mmlabNormalize
from mmdet3d.datasets.vector_map import VectorizedLocalMap
from mmdet3d.models import build_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import ROOT, atomic_json, digest, load_config, resolve

AXES = ('longitudinal_x', 'lateral_y')
VEHICLES = {'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'motorcycle', 'bicycle'}


def stratum(row):
    end = np.asarray(row['gt'])[-1]
    if np.linalg.norm(end) < 1:
        return 'stopped'
    if end[1] >= 2:
        return 'left'
    if end[1] <= -2:
        return 'right'
    return 'straight'


def sample(rows, count, all_valid):
    groups = defaultdict(list)
    valid = [r for r in rows if all(r['valid_mask'])]
    for r in valid:
        groups[stratum(r)].append(r)
    if set(groups) != {'stopped', 'straight', 'left', 'right'}:
        raise ValueError('Missing a maneuver stratum in the reference split')
    selected, examples = set(), set()
    for name, candidates in groups.items():
        # Uniform deterministic token hash order, one frame per scene per stratum.
        seen = set()
        for r in sorted(candidates, key=lambda r: hashlib.sha256(r['token'].encode()).digest()):
            if r['scene_token'] in seen:
                continue
            if not seen:
                examples.add(r['index'])
            selected.add(r['index'])
            seen.add(r['scene_token'])
            if len(seen) == count:
                break
        if len(seen) < count:
            raise ValueError(f'Only {len(seen)} different scenes for {name}')
    if all_valid:
        selected = {r['index'] for r in valid}
    starts, end = {}, {}
    for r in rows:
        scene = r['scene_token']
        if r['start_of_scene']:
            starts[scene] = r['index']
        if r['index'] in selected:
            end[scene] = r['index']
    replay = sorted(i for s in end for i in range(starts[s], end[s] + 1))
    return selected, examples, replay


def annotation_rows(dataset):
    rows = []
    for idx, info in enumerate(dataset.data_infos):
        gt = np.cumsum(info['gt_ego_fut_trajs'][:6], axis=0)
        rows.append(dict(index=idx, token=info['token'], scene_token=info['scene_token'],
                         scene=info['scene_name'], start_of_scene=not info['prev'],
                         gt=gt, valid_mask=info['gt_ego_fut_masks'][:6]))
    return rows


def planning_dataset(cfg):
    # Drop expensive mesh, collision and detector labels that have no path to
    # this planning head. Preserve the original image, BDA, command and poses.
    vcfg = cfg.data.test.copy()
    vcfg.test_mode = True
    aug = vcfg.pipeline[0].copy()
    steps = {s.type: s.copy() for s in aug.transforms}
    keys = ['gt_ego_lcf_feat', 'gt_ego_fut_cmd', 'gt_ego_fut_trajs', 'img_inputs']
    steps['LoadAnnotationsBEVDepth'].with_2d_bbox = False
    steps['Collect3D']['keys'] = keys
    aug.transforms = [steps[k] for k in ('PrepareImageInputs', 'LoadAnnotationsBEVDepth',
                       'LoadGTPlaner', 'DefaultFormatBundle3D', 'Collect3D')]
    vcfg.pipeline = [aug]
    return build_dataset(vcfg)


def correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    centered = np.linalg.norm(a-a.mean()) * np.linalg.norm(b-b.mean())
    return dict(pearson=float(np.dot(a-a.mean(), b-b.mean())/centered) if centered else None,
                cosine=float(np.dot(a, b)/norm) if norm else None)


def waypoint_attributions(bev, trajectory, ego=None, details=False):
    """Unchanged channel L2 of Grad×F; separately retain gradient and ego evidence."""
    maps, gradients, ego_energy, bev_energy = [], [], [], []
    inputs = (bev,) if ego is None else (bev, ego)
    for d in range(2):
        for t in range(len(trajectory)):
            last = d == 1 and t == len(trajectory)-1
            grads = torch.autograd.grad(trajectory[t, d], inputs, retain_graph=not last)
            product = grads[0] * bev.detach()
            maps.append(torch.linalg.vector_norm(product, dim=1)[0])
            gradients.append(torch.linalg.vector_norm(grads[0], dim=1)[0])
            bev_energy.append(product.square().sum())
            if ego is not None:
                ego_energy.append((grads[1] * ego.detach()).square().sum())
    result = torch.stack(maps).reshape(2, len(trajectory), *bev.shape[-2:]).detach().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Non-finite BEV attributions')
    if not details:
        return result
    gradient = torch.stack(gradients).reshape(2, len(trajectory), *bev.shape[-2:]).mean(1).cpu().numpy()
    feature = bev.detach().norm(dim=1)[0].cpu().numpy()
    stats = dict(grad_x_input_vs_feature=[correlation(m.mean(0), feature) for m in result],
                 grad_x_input_vs_grad=[correlation(m.mean(0), g) for m, g in zip(result, gradient)])
    if ego is not None:
        e = torch.stack(ego_energy).reshape(2, -1).mean(1).cpu().numpy()
        v = torch.stack(bev_energy).reshape(2, -1).mean(1).cpu().numpy()
        ratio = np.divide(e, v, out=np.zeros_like(e), where=v>0)
        stats['ego_energy'] = dict(definition='mean over waypoints of sum((input * grad)^2)',
                                  ego=e.tolist(), bev=v.tolist(), ego_elements=ego.numel(),
                                  bev_elements=bev.numel(), raw_ratio=ratio.tolist(),
                                  per_element_ratio=(ratio * bev.numel()/ego.numel()).tolist())
    return result, stats


def head_trajectory(head, bev, ego, cmd, metas):
    out = head(dict(img_bev_feat=[bev]), ego, cmd, img_metas=metas)
    return out['ego_fut_preds'][0, int(cmd[0].argmax())].cumsum(0)


def deletion_check(head, bev, ego, cmd, metas, raw, pred, seed, repeats):
    """Zero all channels at exactly 5% of cells, compare with seeded random masks."""
    cells = raw.shape[-2] * raw.shape[-1]
    count = max(1, int(np.ceil(.05*cells)))
    rng = np.random.default_rng(seed)
    memory = head.memory_traj.detach().clone() if head.memory_traj is not None else None
    def effect(indices):
        head.memory_traj = None if memory is None else memory.clone()
        deleted = bev.detach().clone().flatten(2)
        deleted[:, :, torch.as_tensor(indices.copy(), device=bev.device)] = 0
        with torch.no_grad():
            path = head_trajectory(head, deleted.reshape_as(bev), ego, cmd, metas).cpu().numpy()
        return float(np.linalg.norm(path-pred, axis=1).mean())
    values = []
    assert effect(np.empty(0, dtype=np.int64)) < 1e-4, 'Counterfactual head changed the clean trajectory'
    for heat in raw:
        top = effect(np.argsort(heat.ravel())[-count:])
        random = [effect(rng.choice(cells, count, replace=False)) for _ in range(repeats)]
        values.append(dict(top5_delta_traj_m=top, random5_delta_traj_m=float(np.mean(random)),
                           win_rate=float(np.mean(top > np.asarray(random))), random_trials=random))
    return values


HISTORY_STATE = ('history_bev', 'history_bev_before_encoder', 'history_seq_ids',
                 'history_forward_augs', 'history_sweep_time')


def encoder_state(model):
    return {key: None if getattr(model, key) is None else getattr(model, key).detach().clone()
            for key in HISTORY_STATE}


def restore_encoder(model, state):
    for key, value in state.items():
        setattr(model, key, None if value is None else value.clone())


def verify_cpu_head(head, bev, meta, status, cmd, expected_traj, expected_maps):
    """Independently check actual device backward on the first attributed BEV."""
    cpu_head = deepcopy(head).cpu()
    # The two supported heads only write trajectory memory; it does not enter
    # the trajectory decoder. The forward value comparison also checks this.
    cpu_head.reset_memory()
    cpu_bev = bev.detach().cpu().requires_grad_(True)
    status_cpu = [value.cpu() for value in status]
    cmd_cpu = [value.cpu() for value in cmd]
    out = cpu_head(dict(img_bev_feat=[cpu_bev]), status_cpu, cmd_cpu, img_metas=meta)
    cpu_traj = out['ego_fut_preds'][0, int(cmd_cpu[0].argmax())].cumsum(0)
    traj_error = float(np.abs(cpu_traj.detach().numpy() - expected_traj).max())
    maps = waypoint_attributions(cpu_bev, cpu_traj)
    relative_l2 = np.linalg.norm((maps - expected_maps).reshape(2, -1), axis=1) / np.maximum(
        np.linalg.norm(maps.reshape(2, -1), axis=1), 1e-12)
    if traj_error > 0.05 or not np.all(relative_l2 < 0.05):
        raise ValueError(f'CPU/PPU planning-head mismatch: {traj_error=} m, {relative_l2=}')
    return dict(max_waypoint_error_m=traj_error, map_relative_l2_error=relative_l2.tolist())


def geometry(info, pred, gt, classes, vector_map, assert_near_origin=False):
    # LSS uses ego at CAM_FRONT timestamp. Label displacements are from the
    # LiDAR-timestamp ego origin, already in ego axes (not the LiDAR sensor).
    # Lift the model's planar output with zero vertical displacement.
    camera = info['cams']['CAM_FRONT']
    front_rot = Quaternion(camera['ego2global_rotation']).rotation_matrix
    lidar_ego_rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    def to_bev(path):
        xyz = np.vstack([np.zeros(2), path])
        xyz = np.column_stack([xyz, np.zeros(len(xyz))])
        xyz = xyz @ lidar_ego_rot.T + info['ego2global_translation']
        return ((xyz - camera['ego2global_translation']) @ front_rot)[:, :2].tolist()
    yaw = np.degrees(np.arctan2(front_rot[1, 0], front_rot[0, 0]))
    lanes = vector_map.gen_vectorized_samples(info['map_location'], camera['ego2global_translation'],
                                               yaw, False, False)['gt_vecs_pts_loc'].instance_list
    boxes = []
    ann = info['ann_infos']
    unit = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]]) / 2
    for b, label in zip(ann['gt_boxes_3d'], ann['gt_labels_3d']):
        if classes[label] in VEHICLES:
            c, s = np.cos(b[6]), np.sin(b[6])
            corners = (unit * b[3:5]) @ [[c, s], [-s, c]] + b[:2]
            boxes.append(corners.tolist())
    pred_bev, gt_bev = to_bev(pred), to_bev(gt)
    origin_errors = [float(np.linalg.norm(path[0])) for path in (pred_bev, gt_bev)]
    # Independent homogeneous transform. Different sensor timestamps imply a
    # real nonzero LiDAR-ego origin in CAM_FRONT ego for a moving vehicle.
    front_pose, lidar_pose = np.eye(4), np.eye(4)
    front_pose[:3, :3], front_pose[:3, 3] = front_rot, camera['ego2global_translation']
    lidar_pose[:3, :3], lidar_pose[:3, 3] = lidar_ego_rot, info['ego2global_translation']
    expected_origin = (np.linalg.inv(front_pose) @ lidar_pose)[:2, 3]
    residual = max(float(np.linalg.norm(np.asarray(path[0])-expected_origin)) for path in (pred_bev, gt_bev))
    assert residual < 1e-6
    assert np.array_equal(pred_bev[0], gt_bev[0])
    if assert_near_origin:
        assert max(origin_errors) < .05, f'Example origin mismatch: {origin_errors}'
    return dict(pred=pred_bev, gt=gt_bev, origin_errors_m=origin_errors, vehicles=boxes,
                transform_origin_residual_m=residual, near_origin_asserted=assert_near_origin,
                lidar_minus_camera_timestamp_us=info['timestamp']-camera['timestamp'],
                dividers=[np.asarray(line.coords)[:, :2].tolist() for line in lanes])


def render(heat, extent, name, subtitle, dest, overlay=None, raw_vmax=None):
    fig, ax = plt.subplots(figsize=(7.1, 6.2), layout='constrained')
    # Share is directly comparable numerically; use a power scale to show tails.
    image = ax.imshow(100 * heat if raw_vmax is None else heat, extent=extent, origin='lower', interpolation='nearest',
                      cmap='magma', **(dict(norm=PowerNorm(0.35, vmin=0, vmax=max(float(heat.max()) * 100, 1e-12)))
                      if raw_vmax is None else dict(vmin=0, vmax=raw_vmax)))
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, shrink=.77, pad=.025)
    bar.set_label('Relative cell share (%) · per-image PowerNorm' if raw_vmax is None
                  else f'Raw |Grad×F| · fixed linear [0, {raw_vmax:g}]')
    if overlay is not None:
        for field, color, width in [('dividers', '#b7bbcf', .65), ('vehicles', '#7ddcff', .9)]:
            ax.add_collection(LineCollection(overlay[field], colors=color, linewidths=width, alpha=.76))
        handles = [Line2D([], [], color='#b7bbcf', label='GT divider'),
                   Line2D([], [], color='#7ddcff', label='GT vehicle')]
        for key, color, style, label in [('gt', '#46ffbf', '-', 'GT trajectory'),
                                          ('pred', '#ffdf54', '--', 'Prediction')]:
            p = np.asarray(overlay[key])
            line, = ax.plot(*p.T, ls=style, color=color, marker='.' if key == 'pred' else None,
                            linewidth=1.7, label=label)
            handles.append(line)
        # At a full 102.4 m field of view a stopped trajectory can be sub-pixel.
        paths = np.concatenate([overlay['pred'], overlay['gt']])
        if np.ptp(paths, axis=0).max() < 2:
            inset = ax.inset_axes([.59, .63, .37, .30])
            inset.set_facecolor('#252333')
            for key, color, style in [('gt', '#46ffbf', '-'), ('pred', '#ffdf54', '--')]:
                p = np.asarray(overlay[key]) - paths[0]
                inset.plot(*p.T, color=color, ls=style, marker='.', ms=3)
            inset.set_aspect('equal', adjustable='datalim')
            inset.grid(False)
            inset.tick_params(colors='white', labelsize=7, pad=1)
            inset.set_title('Displacement detail (m)', color='white', fontsize=8)
        ax.legend(handles=handles, loc='lower left', fontsize=8, frameon=True, facecolor='#292534',
                  labelcolor='white', framealpha=.9, ncol=2)
    ax.set(xlim=extent[:2], ylim=extent[2:], xlabel='Longitudinal x (m, forward positive)',
           ylabel='Lateral y (m, left positive)', aspect='equal')
    ax.set_title(name + '\n' + subtitle, fontsize=12)
    fig.savefig(dest, dpi=145)
    plt.close(fig)


def render_raw_comparison(outputs, destination, vmax=0.001):
    """Compare model/axis aggregate amplitudes with one fixed linear color bar."""
    fig, axes = plt.subplots(len(outputs), 2, figsize=(12, 5.3*len(outputs)),
                             squeeze=False, layout='constrained')
    for row, folder in enumerate(map(Path, outputs)):
        summary = json.loads((folder / 'summary.json').read_text())
        arrays = np.load(folder / 'aggregate.npz')
        for d, axis in enumerate(AXES):
            raw = arrays['mean_raw'][d]
            ax = axes[row, d]
            image = ax.imshow(raw, extent=arrays['extent'], origin='lower', cmap='magma',
                              interpolation='nearest', vmin=0, vmax=vmax)
            title = (f'{Path(summary["config"]).stem} · {axis}\n'
                     f'raw mean-map q99={np.quantile(raw,.99):.3g}, max={raw.max():.3g}')
            if summary['mean_ego_energy']:
                title += f'\nmean Ego/BEV E={summary["mean_ego_energy"]["raw_ratio"][d]:.3g}'
            ax.set(xlabel='Longitudinal x (m)', ylabel='Lateral y (m)')
            ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.8, label='Raw |Grad×F| · shared fixed linear scale')
    fig.savefig(destination, dpi=145)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'checkpoint', 'out', 'figures'):
        ap.add_argument('--' + key, type=resolve, required=True)
    ap.add_argument('--reference', type=resolve, help='Optional final EMA rank JSONL directory for numerical parity')
    ap.add_argument('--per-stratum', type=int, default=6)
    ap.add_argument('--all-valid', action='store_true',
                    help='Attribute every complete-future val frame, still saving four examples')
    ap.add_argument('--raw-vmax', type=float, default=0.001, help='Fixed raw color maximum, identical across models/axes/frames')
    ap.add_argument('--random-deletions', type=int, default=20)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    if args.workers < 0 or args.per_stratum < 1 or args.random_deletions < 1 or args.raw_vmax <= 0:
        ap.error('Invalid workers or per-stratum count')
    for p in [args.out, args.figures]:
        if p.exists() and any(p.iterdir()):
            ap.error(f'Choose empty output directories ({p})')
        p.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    cfg = load_config(args.config)
    ds = planning_dataset(cfg)
    ref_files = sorted(args.reference.glob('rank[0-9]*.jsonl')) if args.reference else []
    if args.reference:
        rows = sorted((json.loads(line) for f in ref_files for line in f.read_text().splitlines()),
                      key=lambda r: r['index'])
    else:
        rows = annotation_rows(ds)
    if len(ds) != 6019 or [r['index'] for r in rows] != list(range(len(ds))):
        raise ValueError('Expected complete, ordered nuScenes val rows')
    selected, examples, replay = sample(rows, args.per_stratum, args.all_valid)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({k.removeprefix('module.'): v for k,v in cp['state_dict'].items()}, strict=True)
    del cp
    model = model.eval().requires_grad_(False).cuda()
    model.do_history = True  # same as BEVPlanner.forward_test
    black_model = deepcopy(model)
    black = mmlabNormalize(np.zeros((1, 1, 3), np.uint8), **cfg.normalize_cfg).cuda()
    loader = DataLoader(Subset(ds, replay), batch_size=1, shuffle=False, num_workers=args.workers,
                        collate_fn=partial(collate, samples_per_gpu=1))
    extent = [*cfg.grid_config.x[:2], *cfg.grid_config.y[:2]]
    maps = VectorizedLocalMap(cfg.data_root, patch_size=(extent[3]-extent[2], extent[1]-extent[0]),
                              map_classes=['divider'])
    records = []
    total = total_raw = None
    example_data = []
    cpu_check = None
    max_pred_error = 0.
    print(f'Replaying {len(replay)} frames for {len(selected)} paired attributions', flush=True)
    for batch, idx in zip(loader, replay, strict=True):
        data = scatter(batch, [0])[0]
        metas = data['img_metas'][0]
        info = metas[0]['curr']
        row = rows[idx]
        if metas[0]['index'] != idx or info['token'] != row['token']:
            raise ValueError(f'Sample ordering mismatch at {idx}')
        active = idx in selected
        before = encoder_state(model) if active else None
        imgs = data['img_inputs'][0]
        with torch.no_grad():
            results = model.extract_img_bev_feat(imgs, metas)
            dark = black_model.extract_img_bev_feat([black.expand_as(imgs[0]).contiguous(), *imgs[1:]], metas)
        after = encoder_state(model) if active else None
        bev = results['img_bev_feat'][0].detach().requires_grad_(active)
        cmd = data['gt_ego_fut_cmd'][0]
        status = [v.detach().clone().requires_grad_(active and model.planner_head.with_ego_status)
                  for v in data['gt_ego_lcf_feat'][0]]
        with torch.set_grad_enabled(active):
            preds = model.planner_head(dict(img_bev_feat=[bev]), status,
                                       cmd, img_metas=metas)['ego_fut_preds']
            command = int(cmd[0].argmax())
            traj = preds[0, command].cumsum(0)
        model.planner_head.memory_traj = model.planner_head.memory_traj.detach()
        pred = traj.detach().cpu().numpy()
        gt = data['gt_ego_fut_trajs'][0][0].cpu().numpy()
        if command != row.get('command', command) or not np.allclose(gt, row['gt'], atol=1e-6):
            raise ValueError(f'Annotation mismatch at {idx}')
        if not np.isfinite(pred).all():
            raise ValueError(f'Non-finite prediction at {idx}')
        if ref_files:
            error = float(np.max(np.abs(pred - row['pred'])))
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError(f'Baseline prediction mismatch at {idx}: {error} m')
            max_pred_error = max(max_pred_error, error)
        dark_bev = dark['img_bev_feat'][0].detach().requires_grad_(active)
        with torch.set_grad_enabled(active):
            dark_traj = head_trajectory(black_model.planner_head, dark_bev,
                                       data['gt_ego_lcf_feat'][0], cmd, metas)
        black_model.planner_head.memory_traj = black_model.planner_head.memory_traj.detach()
        if not active:
            continue
        per_waypoint, extra = waypoint_attributions(bev, traj, status[0] if status[0].requires_grad else None, True)
        dark_maps = waypoint_attributions(dark_bev, dark_traj).mean(1)
        counter_head = deepcopy(model.planner_head)
        loo = []
        for camera_idx in range(imgs[0].shape[1]):
            restore_encoder(model, before)
            altered = imgs[0].clone()
            altered[:, camera_idx] = black.expand_as(altered[:, camera_idx])
            with torch.no_grad():
                feature = model.extract_img_bev_feat([altered, *imgs[1:]], metas)['img_bev_feat'][0]
            feature = feature.detach().requires_grad_(True)
            counter_head.reset_memory()
            output = head_trajectory(counter_head, feature, data['gt_ego_lcf_feat'][0], cmd, metas)
            loo.append(waypoint_attributions(feature, output).mean(1))
        restore_encoder(model, after)
        loo_mean = np.mean(loo, axis=0)
        del before, after

        if cpu_check is None:
            cpu_check = verify_cpu_head(model.planner_head, bev, metas, data['gt_ego_lcf_feat'][0],
                                        cmd, pred, per_waypoint)
            cpu_check['token'] = row['token']
        raw = per_waypoint.mean(axis=1, dtype=np.float64)
        mass = raw.sum(axis=(1, 2))
        share = np.divide(raw, mass[:, None, None], out=np.zeros_like(raw), where=mass[:, None, None] > 0)
        total = share.copy() if total is None else total + share
        total_raw = raw.copy() if total_raw is None else total_raw + raw
        extra.update(x_vs_y=correlation(raw[0], raw[1]),
                     clean_vs_image_black=[correlation(a,b) for a,b in zip(raw, dark_maps)],
                     clean_vs_loo_mean=[correlation(a,b) for a,b in zip(raw, loo_mean)],
                     deletion=deletion_check(counter_head, bev, data['gt_ego_lcf_feat'][0], cmd, metas,
                                             raw, pred, idx, args.random_deletions))
        rec = dict(index=idx, token=row['token'], scene=row['scene'], stratum=stratum(row),
                   raw_spatial_sum=mass.tolist(), raw_q99=np.quantile(raw, .99, axis=(1,2)).tolist(),
                   raw_max=raw.max(axis=(1,2)).tolist(), peak_cell_share=share.max(axis=(1, 2)).tolist(), **extra,
                   front_half_share=share[:, :, share.shape[-1] // 2:].sum(axis=(1, 2)).tolist())
        records.append(rec)
        np.savez_compressed(args.out / f'maps_{idx}.npz', raw_per_waypoint=per_waypoint,
                            image_black=dark_maps, loo_mean=loo_mean)
        if idx in examples:
            stem = f"{rec['stratum']}_{rec['scene']}_{idx}"
            overlay = geometry(info, pred, gt, cfg.class_names, maps,
                               assert_near_origin=rec['stratum'] == 'stopped')
            atomic_json(args.out / f'{stem}.json', dict(**rec, **overlay, extent=extent))
            np.savez_compressed(args.out / f'{stem}.npz', raw_per_waypoint=per_waypoint, share=share)
            example_data.append((stem, rec, raw, share, overlay))
            for d, axis in enumerate(AXES):
                strength = f'raw q99={rec["raw_q99"][d]:.3g}, max={rec["raw_max"][d]:.3g}'
                if 'ego_energy' in rec:
                    strength += f' · Ego/BEV E={rec["ego_energy"]["raw_ratio"][d]:.3g}'
                subtitle = (f'{args.config.stem} · {rec["stratum"]}\n{strength}\n'
                            f'LiDAR/CAM ego origin separation={overlay["origin_errors_m"][0]:.4f} m')
                render(raw[d], extent, axis.replace('_', ' ').capitalize() + ' raw attribution',
                       subtitle, args.figures / f'{stem}_{axis}_raw.png', overlay, args.raw_vmax)
                render(share[d], extent, axis.replace('_', ' ').capitalize() + ' attribution',
                       subtitle,
                       args.figures / f'{stem}_{axis}.png', overlay)
        if len(records) % 10 == 0:
            print(f'Attributed {len(records)}/{len(selected)}', flush=True)
    if {r['index'] for r in records} != selected:
        raise RuntimeError('Incomplete attribution run')
    mean = total / len(records)
    mean_raw = total_raw / len(records)
    np.savez_compressed(args.out / 'aggregate.npz', mean_cell_share=mean, mean_raw=mean_raw, extent=extent)
    for d, axis in enumerate(AXES):
        strength = f'raw mean-map q99={np.quantile(mean_raw[d], .99):.3g}, max={mean_raw[d].max():.3g}'
        if 'ego_energy' in records[0]:
            strength += f' · mean Ego/BEV E={np.mean([r["ego_energy"]["raw_ratio"][d] for r in records]):.3g}'
        render(mean_raw[d], extent, f'Mean {axis.replace("_", " ")} raw attribution',
               f'{args.config.stem} · {len(records)} frames\n{strength}',
               args.figures / f'aggregate_{axis}_raw.png', raw_vmax=args.raw_vmax)
        render(mean[d], extent, f'Mean {axis.replace("_", " ")} attribution',
               f'{args.config.stem} · {len(records)} frames\n{strength}', args.figures / f'aggregate_{axis}.png')
    ann = Path(cfg.data.test.ann_file)
    sources = [Path(__file__), args.checkpoint, *ref_files, ann.with_suffix('.records'),
               ann.with_suffix('.record_index.npz')]
    atomic_json(args.out / 'summary.json', dict(config=str(args.config), checkpoint=str(args.checkpoint),
                config_sha256=hashlib.sha256(cfg.pretty_text.encode()).hexdigest(),
                source_sha256={str(p):digest(p) for p in sources}, argv=sys.argv,
                cpu_head_check=cpu_check, axis_order=AXES, normalization='channel L2 per waypoint, mean over time, unit spatial sum',
                scope='all complete futures' if args.all_valid else 'GT maneuver-balanced sample',
                frames=len(records), replayed_frames=len(replay), scenes=len({r['scene'] for r in records}),
                max_reference_prediction_error_m=max_pred_error if ref_files else None, examples=sorted(examples),
                mean_front_half_share=np.mean([r['front_half_share'] for r in records], axis=0).tolist(),
                mean_raw_spatial_sum=np.mean([r['raw_spatial_sum'] for r in records], axis=0).tolist(),
                mean_raw_q99=np.mean([r['raw_q99'] for r in records], axis=0).tolist(),
                mean_raw_max=np.mean([r['raw_max'] for r in records], axis=0).tolist(),
                mean_normalized_peak=np.mean([r['peak_cell_share'] for r in records], axis=0).tolist(),
                mean_x_y_correlation={k:float(np.mean([r['x_vs_y'][k] for r in records])) for k in ('pearson', 'cosine')},
                mean_spatial_correlations={field: [{k:float(np.mean([r[field][d][k] for r in records]))
                    for k in ('pearson', 'cosine')} for d in range(2)] for field in
                    ('clean_vs_image_black', 'clean_vs_loo_mean', 'grad_x_input_vs_feature', 'grad_x_input_vs_grad')},
                mean_ego_energy={key:np.mean([r['ego_energy'][key] for r in records], axis=0).tolist()
                    for key in ('ego', 'bev', 'raw_ratio', 'per_element_ratio')} if 'ego_energy' in records[0] else None,
                deletion_summary=[{k:float(np.mean([r['deletion'][d][k] for r in records]))
                                   for k in ('top5_delta_traj_m','random5_delta_traj_m','win_rate')} for d in range(2)],
                intervention_protocol=dict(image_black='all current/history cameras black, independent history',
                    loo='mean attribution of six leave-one-current-camera-black interventions; clean preceding history',
                    deletion='zero all BEV channels at top ceil(5% spatial cells) versus same-size random sets; mean waypoint L2',
                    random_trials_per_frame_axis=args.random_deletions, raw_color_vmax=args.raw_vmax),
                max_example_origin_error_m=max(max(v[4]['origin_errors_m']) for v in example_data),
                max_example_transform_origin_residual_m=max(v[4]['transform_origin_residual_m'] for v in example_data),
                near_origin_example={v[0]:v[4]['origin_errors_m'] for v in example_data if v[4]['near_origin_asserted']},
                origin_note='Absolute <0.05 m assertion applies to the stopped example only; '
                            'moving examples retain the measured LiDAR/CAM_FRONT timestamp displacement. '
                            'All examples assert identical pred/GT origins and independent rigid-transform residual <1e-6 m.',
                records=records))
    print('PASS', args.out, flush=True)


if __name__ == '__main__':
    main()
