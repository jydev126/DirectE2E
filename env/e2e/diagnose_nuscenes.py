"""Paired Blind Test (all 6019 val frames) and LiDAR Depth/Entropy Audit for DirectE2E nuScenes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from env.e2e.nuscenes_data import NuScenesE2EDataset, _pose_matrix
from env.e2e.train_nuscenes import _move, _traj_dist
from env.navsim.device_guard import initialize_guard
from env.runtime import digest
from mmdet3d.models.fbbev.planner_head.mmp_geometry import lane_direction_compliance, safety_geometry
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner


def _encode_sweep_zero_norm(model, images, intrinsic, extrinsic):
    b, n = images.shape[:2]
    image = torch.zeros(b * n, 3, images.shape[-2], images.shape[-1], device=images.device, dtype=torch.float32)
    feature = model.img_neck(model.img_backbone(image))
    feature = feature.reshape(b, n, *feature.shape[1:])
    eye = torch.eye(3, device=intrinsic.device, dtype=intrinsic.dtype)
    params = (
        extrinsic[..., :3, :3],
        extrinsic[..., :3, 3],
        intrinsic,
        eye.expand(b, n, 3, 3),
        intrinsic.new_zeros(b, n, 3),
        eye.expand(b, 3, 3),
    )
    context, depth = model.depth_net(feature, model.depth_net.get_mlp_input(*params))
    return model.forward_projection(context, depth, intrinsic, extrinsic) + model.backward_projection(
        context, depth, params
    )


def _encode_bev_zero_norm(model, features):
    from mmdet3d.models.fbbev.view_transformation.navsim_projection import align_history

    images = features['images']
    current = _encode_sweep_zero_norm(model, images[:, -1], features['intrinsics'][:, -1], features['camera_to_ego'][:, -1])
    hist_sweeps = [
        _encode_sweep_zero_norm(model, images[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t])
        for t in range(model.history_frames - 1)
    ]
    history, masks = [], []
    for t in range(model.history_frames - 1):
        aligned, mask = align_history(hist_sweeps[t], features['ego_to_current'][:, t])
        history.append(aligned)
        masks.append(mask)
    fused = current + model.temporal(torch.cat([current, *history, *masks], 1))
    bev = model.img_bev_encoder_neck(model.img_bev_encoder_backbone(fused))
    y, x = torch.meshgrid(
        torch.arange(128, device=bev.device, dtype=bev.dtype),
        torch.arange(128, device=bev.device, dtype=bev.dtype),
        indexing='ij',
    )
    xy = torch.stack((x, y), 0)[None].expand(bev.size(0), -1, -1, -1) / 64.0 - 127.0 / 128.0
    return model.position(torch.cat((bev, xy), 1))


def _current_depth_probs(model, features):
    images = features['images'][:, -1]
    intrinsic = features['intrinsics'][:, -1]
    extrinsic = features['camera_to_ego'][:, -1]
    b, n = images.shape[:2]
    image = images.flatten(0, 1).flip(1).float()
    image = (image - model.image_mean) / model.image_std
    feature = model.img_neck(model.img_backbone(image))
    feature = feature.reshape(b, n, *feature.shape[1:])
    eye = torch.eye(3, device=intrinsic.device, dtype=intrinsic.dtype)
    params = (
        extrinsic[..., :3, :3],
        extrinsic[..., :3, 3],
        intrinsic,
        eye.expand(b, n, 3, 3),
        intrinsic.new_zeros(b, n, 3),
        eye.expand(b, 3, 3),
    )
    _, depth = model.depth_net(feature, model.depth_net.get_mlp_input(*params))
    return depth  # [B, 6, 118, 16, 44]


def _resolve_lidar_path(data_root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    s = str(raw_path)
    if 'samples/' in s:
        cand = data_root / s[s.index('samples/') :]
        if cand.is_file():
            return cand
    raise FileNotFoundError(f'LiDAR file not found: {raw_path}')


def _depth_audit(model, ds, data_root: Path, device, stride=10):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version='v1.0-trainval', dataroot=str(data_root), verbose=False)
    indices = list(range(0, len(ds), stride))
    bins = torch.arange(118, device=device, dtype=torch.float32) * 0.5 + 1.0

    ent_sum = 0.0
    eff_sum = 0.0
    peak_sum = 0.0
    exp_d_sum = 0.0
    n_cells = 0

    buckets = {
        'all': [0, 0.0, 0.0, 0.0],       # count, abs, sq, absrel
        '1_15m': [0, 0.0, 0.0, 0.0],
        '15_30m': [0, 0.0, 0.0, 0.0],
        '30_60m': [0, 0.0, 0.0, 0.0],
        'vehicle_fg': [0, 0.0, 0.0, 0.0],
        'non_vehicle_bg': [0, 0.0, 0.0, 0.0],
    }

    for count, idx in enumerate(indices, 1):
        x_cpu, _ = ds[idx]
        x = {k: v[None].to(device) for k, v in x_cpu.items()}
        with torch.no_grad():
            probs = _current_depth_probs(model, x)[0]  # [6, 118, 16, 44]
        # Verify probability normalization
        if count == 1:
            s_max = float((probs.sum(1) - 1.0).abs().max().item())
            assert s_max < 1e-3, f'Depth probs not normalized: max err {s_max}'

        ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(1)  # [6, 16, 44]
        pred_d = (probs * bins[None, :, None, None]).sum(1).cpu().numpy()  # [6, 16, 44]
        ent_sum += float(ent.sum().item())
        eff_sum += float(ent.exp().sum().item())
        peak_sum += float(probs.max(1).values.sum().item())
        exp_d_sum += float(pred_d.sum())
        n_cells += int(ent.numel())

        # Load LiDAR points -> ego -> each camera -> 16x16 nearest valid point
        info = ds.infos[idx]
        pts = np.fromfile(str(_resolve_lidar_path(data_root, info['lidar_path'])), dtype=np.float32).reshape(-1, 5)[:, :3]
        l2e_r = Quaternion(info['lidar2ego_rotation']).rotation_matrix
        l2e_t = np.asarray(info['lidar2ego_translation'], dtype=np.float64)
        pts_ego = pts.astype(np.float64) @ l2e_r.T + l2e_t

        # Current-frame vehicle 3D box corners in ego frame for foreground mask
        sample = nusc.get('sample', info['token'])
        e2g_r = Quaternion(info['ego2global_rotation']).rotation_matrix
        e2g_t = np.asarray(info['ego2global_translation'], dtype=np.float64)
        veh_corners_ego = []
        for atok in sample['anns']:
            ann = nusc.get('sample_annotation', atok)
            if not ann['category_name'].startswith('vehicle.'):
                continue
            box = nusc.get_box(atok)
            box.translate(-e2g_t)
            box.rotate(Quaternion(info['ego2global_rotation']).inverse)
            veh_corners_ego.append(box.corners().T)  # [8, 3]

        intr = x_cpu['intrinsics'][-1].numpy().astype(np.float64)     # [6, 3, 3]
        c2e = x_cpu['camera_to_ego'][-1].numpy().astype(np.float64)   # [6, 4, 4]
        for c in range(6):
            e2c = np.linalg.inv(c2e[c])
            pts_cam = pts_ego @ e2c[:3, :3].T + e2c[:3, 3]
            z = pts_cam[:, 2]
            m = (z >= 1.0) & (z < 60.0)
            if not m.any():
                continue
            uv = (pts_cam[m] @ intr[c].T)
            u = uv[:, 0] / uv[:, 2]
            v = uv[:, 1] / uv[:, 2]
            zc = z[m]
            in_img = (u >= 0.0) & (u < 704.0) & (v >= 0.0) & (v < 256.0)
            if not in_img.any():
                continue
            bx = (u[in_img] // 16).astype(np.int32)
            by = (v[in_img] // 16).astype(np.int32)
            zb = zc[in_img]
            gt_grid = np.full((16, 44), np.inf, dtype=np.float64)
            np.minimum.at(gt_grid, (by, bx), zb)
            vm = np.isfinite(gt_grid)
            if not vm.any():
                continue

            # Build vehicle foreground 16x44 mask from projected 3D box corners
            fg_mask = np.zeros((16, 44), dtype=bool)
            for corners in veh_corners_ego:
                cc = corners @ e2c[:3, :3].T + e2c[:3, 3]
                if (cc[:, 2] < 1.0).all():
                    continue
                pos = cc[cc[:, 2] >= 0.5]
                if len(pos) < 2:
                    continue
                uvc = pos @ intr[c].T
                uc = uvc[:, 0] / uvc[:, 2]
                vc = uvc[:, 1] / uvc[:, 2]
                u0, u1 = int(max(0, np.floor(uc.min() / 16))), int(min(43, np.floor(uc.max() / 16)))
                v0, v1 = int(max(0, np.floor(vc.min() / 16))), int(min(15, np.floor(vc.max() / 16)))
                if u0 <= u1 and v0 <= v1:
                    fg_mask[v0 : v1 + 1, u0 : u1 + 1] = True

            err = pred_d[c] - gt_grid
            for bname, bmask in [
                ('all', vm),
                ('1_15m', vm & (gt_grid < 15.0)),
                ('15_30m', vm & (gt_grid >= 15.0) & (gt_grid < 30.0)),
                ('30_60m', vm & (gt_grid >= 30.0)),
                ('vehicle_fg', vm & fg_mask),
                ('non_vehicle_bg', vm & (~fg_mask)),
            ]:
                if bmask.any():
                    eb = err[bmask]
                    gb = gt_grid[bmask]
                    buckets[bname][0] += int(bmask.sum())
                    buckets[bname][1] += float(np.abs(eb).sum())
                    buckets[bname][2] += float((eb * eb).sum())
                    buckets[bname][3] += float((np.abs(eb) / gb).sum())
        if count % 100 == 0 or count == len(indices):
            print(f'[depth_audit] {count}/{len(indices)} frames', flush=True)

    summary = dict(
        frames=len(indices),
        cameras_per_frame=6,
        entropy_nats=ent_sum / max(n_cells, 1),
        max_entropy_nats=float(np.log(118.0)),
        effective_bins=eff_sum / max(n_cells, 1),
        mean_peak_prob=peak_sum / max(n_cells, 1),
        mean_expected_depth_m=exp_d_sum / max(n_cells, 1),
        lidar_depth={},
    )
    for bname, (cnt, ab, sq, ar) in buckets.items():
        if cnt > 0:
            summary['lidar_depth'][bname] = dict(
                blocks=cnt,
                mae_m=ab / cnt,
                rmse_m=float(np.sqrt(sq / cnt)),
                absrel=ar / cnt,
            )
    return summary


class PairedNuScenesDataset(torch.utils.data.Dataset):
    def __init__(self, ds: NuScenesE2EDataset):
        self.ds = ds
        # Map each sample to its scene_token for cross-scene donor selection
        scenes = [str(ds.infos[i]['scene_token']) for i in range(len(ds))]
        by_scene = {}
        for i, sc in enumerate(scenes):
            by_scene.setdefault(sc, []).append(i)
        all_scenes = sorted(by_scene)
        self.donors = np.empty(len(ds), dtype=np.int64)
        for i in range(len(ds)):
            tok = ds.tokens[i]
            seed = int(hashlib.sha256(tok.encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(seed)
            other_scenes = [s for s in all_scenes if s != scenes[i]]
            d_scene = other_scenes[int(rng.integers(0, len(other_scenes)))]
            cand = by_scene[d_scene]
            self.donors[i] = cand[int(rng.integers(0, len(cand)))]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y = self.ds[idx]
        donor_x, _ = self.ds[int(self.donors[idx])]
        x['donor_images'] = donor_x['images']
        return x, y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/e2e/nuscenes_base.json'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('work_dirs/e2e/nuscenes_cache'))
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--depth-stride', type=int, default=10)
    a = p.parse_args()

    rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    proof = initialize_guard()
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    if world > 1:
        dist.init_process_group('nccl')

    cfg = json.loads(a.config.read_text())
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    torch.set_num_threads(4)

    ds = NuScenesE2EDataset(a.data_root, a.cache, split='val', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    paired_ds = PairedNuScenesDataset(ds)
    indices = list(range(rank, len(ds), world))
    loader = DataLoader(paired_ds, sampler=indices, batch_size=int(cfg['per_device_batch_size']), num_workers=2, pin_memory=True)

    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = NuScenesE2EPlanner(a.config, torch.from_numpy(np.load(a.cache / 'anchors_64_disp.npy')))
    model.load_state_dict(ckpt['ema'], strict=True)
    del ckpt
    model.to(device).eval().requires_grad_(False)

    modes = ('normal', 'image_zero', 'image_shuffle', 'ego_blind', 'bev_blind')
    acc = {m: torch.zeros(14, device=device, dtype=torch.float64) for m in modes}

    with torch.no_grad():
        for step, batch in enumerate(loader):
            x, y = _move(batch, device)
            donor_images = x.pop('donor_images')
            bev_normal = model.encode_bev(x)
            bev_zero = _encode_bev_zero_norm(model, x)
            x_shuf = dict(x, images=donor_images)
            bev_shuf = model.encode_bev(x_shuf)

            gt = y['target'][..., :2]
            valid = y['fut_valid'].bool()
            complete = valid.all(-1)

            for m in modes:
                if m == 'normal':
                    o = model.planner_head(bev_normal, x['ego_status'], x['command'])
                elif m == 'image_zero':
                    o = model.planner_head(bev_zero, x['ego_status'], x['command'])
                elif m == 'image_shuffle':
                    o = model.planner_head(bev_shuf, x['ego_status'], x['command'])
                elif m == 'ego_blind':
                    o = model.planner_head(bev_normal, torch.zeros_like(x['ego_status']), x['command'])
                elif m == 'bev_blind':
                    o = model.planner_head(torch.zeros_like(bev_normal), x['ego_status'], x['command'])
                poses = o['poses']
                err = (poses[..., :2] - gt).norm(dim=-1)
                if complete.any():
                    ec = err[complete]
                    l1 = ec[:, :2].mean(-1).sum()
                    l2 = ec[:, :4].mean(-1).sum()
                    l3 = ec[:, :6].mean(-1).sum()
                    acc[m][0] += l1; acc[m][1] += l2; acc[m][2] += l3
                    acc[m][3] += (l1 + l2 + l3) / 3.0
                    acc[m][5] += complete.sum()
                    geo = safety_geometry(
                        poses[complete, None, :, :2], valid[complete],
                        y['future_boxes'][complete], y['future_valid'][complete],
                        y['sdf'][complete], y['has_valid_map'][complete],
                        exempt_stopped=False, path_heading=poses[complete, None, :, 2],
                    )
                    acc[m][6] += (~geo['nc'][:, 0]).sum()
                    acc[m][7] += (geo['dac'][:, 0] & geo['dac_valid'][:, 0]).sum()
                    acc[m][8] += geo['dac_valid'][:, 0].sum()
                    ddc = lane_direction_compliance(
                        poses[complete, None, :, :2], valid[complete],
                        y['lane_dir'][complete], y['has_valid_map'][complete],
                    )
                    acc[m][12] += (ddc['ddc'][:, 0] & ddc['ddc_valid'][:, 0]).sum()
                    acc[m][13] += ddc['ddc_valid'][:, 0].sum()
                acc[m][9] += _traj_dist(poses[..., :2], valid)
                acc[m][10] += _traj_dist(gt, valid)
                acc[m][11] += len(gt)
            if rank == 0 and (step % 40 == 0 or step + 1 == len(loader)):
                print(f'[blind_test] rank0 step {step+1}/{len(loader)}', flush=True)

    for m in modes:
        if world > 1:
            dist.all_reduce(acc[m])

    depth_summary = None
    if rank == 0:
        depth_summary = _depth_audit(model, ds, a.data_root, device, stride=a.depth_stride)
        paired_summary = {}
        for m in modes:
            v = acc[m].cpu().tolist()
            c_n = max(v[5], 1.0)
            paired_summary[m] = dict(
                l2_1s=v[0] / c_n,
                l2_2s=v[1] / c_n,
                l2_3s=v[2] / c_n,
                avg_l2=v[3] / c_n,
                complete_samples=int(v[5]),
                total_samples=int(v[11]),
                geo_collision_rate=v[6] / c_n,
                dac_rate=v[7] / max(v[8], 1.0),
                ddc_rate=v[12] / max(v[13], 1.0),
                progress_ratio=v[9] / max(v[10], 1e-6),
            )
        out = dict(
            config=str(a.config),
            checkpoint=str(a.checkpoint),
            checkpoint_sha256=digest(a.checkpoint),
            device_proof=proof,
            paired_blind_test=paired_summary,
            depth_audit=depth_summary,
        )
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'verified.json').write_text(json.dumps(out, indent=2) + '\n')
        print(json.dumps(out, indent=2), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
