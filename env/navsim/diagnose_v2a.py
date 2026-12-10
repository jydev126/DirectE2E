"""Final EMA paired visual dependence diagnostics, depth audit, and frozen BEV probe."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sqlite3
import time
import zlib

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from env.navsim.v2a_data import NavtrainV2ADataset
from env.navsim.visual_config import validate_visual_checkpoint
from env.navsim.train_v2a import move, validate
from env.runtime import digest
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.planner_head.navsim_losses import geometry
from mmdet3d.models.fbbev.view_transformation.navsim_projection import align_history


def selected_tokens(index, dataset):
    groups = {}
    with sqlite3.connect(index.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        for i, rowid in enumerate(dataset.ids):
            blob = db.execute('SELECT data FROM scenes WHERE rowid=?', (rowid,)).fetchone()[0]
            history, _ = pickle.loads(zlib.decompress(blob))
            log = history[-1]['cams']['CAM_F0']['data_path'].split('/')[0]
            groups.setdefault(log, []).append(i)
    rng = np.random.default_rng(0)
    logs = sorted(groups)
    queues = {name: list(rng.permutation(groups[name])) for name in logs}
    chosen = []
    while len(chosen) < 1000:
        for name in logs:
            if queues[name]:
                chosen.append((int(queues[name].pop()), name))
            if len(chosen) == 1000:
                break
    ordered = sorted(chosen, key=lambda pair: (pair[1], pair[0]))
    donors = ordered[500:] + ordered[:500]
    assert all(a[1] != b[1] for a, b in zip(ordered, donors))
    return [
        dict(index=i, log=name, token=dataset.tokens[i], donor_index=j, donor_token=dataset.tokens[j], donor_log=other)
        for (i, name), (j, other) in zip(ordered, donors)
    ]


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
    images = features['images']
    current = _encode_sweep_zero_norm(model, images[:, 3], features['intrinsics'][:, 3], features['camera_to_ego'][:, 3])
    hist_sweeps = [
        _encode_sweep_zero_norm(model, images[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t])
        for t in range(3)
    ]
    history, masks = [], []
    for t in range(3):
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
    xy = torch.stack((x, y), 0)[None].expand(bev.size(0), -1, -1, -1) / 64 - 127 / 128
    return model.position(torch.cat((bev, xy), 1))


def _current_depth_probs(model, features):
    images = features['images'][:, 3]
    intrinsic = features['intrinsics'][:, 3]
    extrinsic = features['camera_to_ego'][:, 3]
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
    return depth  # [B, 8, 118, 16, 44]


@torch.no_grad()
def paired_and_depth(model, dataset, records, out, device, depth_limit=200):
    modes = ('normal', 'image_zero', 'image_shuffle', 'ego_blind', 'bev_blind')
    rows = []
    bins = torch.arange(118, device=device, dtype=torch.float32) * 0.5 + 1.0
    ent_sum = eff_sum = peak_sum = exp_d_sum = exp_d_sq_sum = 0.0
    n_depth_cells = 0
    depth_step = max(1, len(records) // max(depth_limit, 1)) if depth_limit > 0 else 0

    for number, record in enumerate(records):
        x, y = dataset[record['index']]
        donor, _ = dataset[record['donor_index']]
        x = {k: v[None].to(device) for k, v in x.items()}
        y = {k: v[None].to(device) for k, v in y.items()}
        bev = model.encode_bev(x)
        bev_zero = _encode_bev_zero_norm(model, x)
        bev_shuf = model.encode_bev(dict(x, images=donor['images'][None].to(device)))

        if depth_step > 0 and (number % depth_step == 0) and (number // depth_step < depth_limit):
            probs = _current_depth_probs(model, x)[0]  # [8, 118, 16, 44]
            if n_depth_cells == 0:
                s_max = float((probs.sum(1) - 1.0).abs().max().item())
                assert s_max < 1e-3, f'Depth probs not normalized: {s_max}'
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
            exp_d = (probs * bins[None, :, None, None]).sum(1)
            ent_sum += float(ent.sum().item())
            eff_sum += float(ent.exp().sum().item())
            peak_sum += float(probs.max(1).values.sum().item())
            exp_d_sum += float(exp_d.sum().item())
            exp_d_sq_sum += float((exp_d * exp_d).sum().item())
            n_depth_cells += int(ent.numel())

        for mode in modes:
            status = x['ego_status']
            feature = bev
            if mode == 'image_zero':
                feature = bev_zero
            elif mode == 'image_shuffle':
                feature = bev_shuf
            elif mode == 'ego_blind':
                status = torch.zeros_like(status)
            elif mode == 'bev_blind':
                feature = torch.zeros_like(feature)
            pred = model.planner_head(feature, status, x['command'])
            path = pred['poses'][..., :2]
            if not torch.isfinite(pred['poses']).all():
                raise FloatingPointError('Nonfinite paired diagnostic')
            error = (path - y['target'][..., :2]).norm(dim=-1)
            safety = geometry(path[:, None], y, pred['poses'][:, None, :, 2])
            length = torch.diff(path, dim=1, prepend=torch.zeros_like(path[:, :1])).norm(dim=-1).sum()
            gt = y['target'][..., :2]
            gt_length = torch.diff(gt, dim=1, prepend=torch.zeros_like(gt[:, :1])).norm(dim=-1).sum()
            rows.append(
                dict(
                    token=record['token'],
                    mode=mode,
                    ade=float(error.mean()),
                    fde=float(error[0, -1]),
                    collision=not bool(safety['nc'][0, 0]),
                    dac=bool(safety['dac'][0, 0]),
                    dac_valid=bool(safety['dac_valid'][0, 0]),
                    progress_m=float(length),
                    gt_progress_m=float(gt_length),
                    poses=pred['poses'][0].cpu().tolist(),
                )
            )
        if (number + 1) % 100 == 0:
            print(json.dumps(dict(event='paired', samples=number + 1)), flush=True)

    summary = {}
    for mode in modes:
        values = [row for row in rows if row['mode'] == mode]
        summary[mode] = {
            key: float(np.mean([v[key] for v in values]))
            for key in ('ade', 'fde', 'collision', 'progress_m', 'gt_progress_m')
        }
        dac_vals = [v['dac'] for v in values if v['dac_valid']]
        summary[mode]['dac_rate'] = float(np.mean(dac_vals)) if dac_vals else float('nan')
        summary[mode]['progress_ratio'] = sum(v['progress_m'] for v in values) / max(
            sum(v['gt_progress_m'] for v in values), 1e-6
        )

    depth_summary = None
    if n_depth_cells > 0:
        mean_d = exp_d_sum / n_depth_cells
        var_d = max(0.0, exp_d_sq_sum / n_depth_cells - mean_d * mean_d)
        depth_summary = dict(
            frames=min(depth_limit, len(records)),
            cameras_per_frame=8,
            entropy_nats=ent_sum / n_depth_cells,
            max_entropy_nats=float(np.log(118.0)),
            effective_bins=eff_sum / n_depth_cells,
            mean_peak_prob=peak_sum / n_depth_cells,
            mean_expected_depth_m=mean_d,
            std_expected_depth_m=float(np.sqrt(var_d)),
        )

    (out / 'paired.json').write_text(
        json.dumps(dict(samples=len(records), summary=summary, depth_audit=depth_summary, rows=rows), indent=2) + '\n'
    )
    return summary, depth_summary


def frozen_probe(model, train, val, out, device, rank=0, world=1, train_stride=1):
    """1x1 linear probe (514 trainable parameters, Adam 1e-3, BCE, 2 epochs, global BS=8)."""
    model.eval().requires_grad_(False)
    versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    torch.manual_seed(0)
    probe_mod = torch.nn.Conv2d(256, 2, 1).to(device)
    probe = DDP(probe_mod, device_ids=[rank]) if world > 1 else probe_mod
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)

    train_sub = Subset(train, list(range(0, len(train), train_stride))) if train_stride > 1 else train
    per_dev = max(1, 8 // world)
    train_sampler = DistributedSampler(train_sub, num_replicas=world, rank=rank, shuffle=False) if world > 1 else None
    train_loader = DataLoader(
        train_sub,
        sampler=train_sampler,
        batch_size=per_dev,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val,
        sampler=range(rank, len(val), world),
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    t0 = time.perf_counter()
    for epoch in range(2):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for step, item in enumerate(train_loader):
            x, y = move(item, device)
            with torch.no_grad():
                feature = model.encode_bev(x)
            packed = y['semantics'].long()
            target = torch.stack((((packed >> 3) & 1), (packed & 1)), 1).float()
            valid = torch.stack((torch.ones_like(y['has_valid_map']), y['has_valid_map']), 1).to(feature)
            loss = (F.binary_cross_entropy_with_logits(probe(feature), target, reduction='none') * valid[:, :, None, None]).sum() / (
                valid.sum() * 128 * 128
            ).clamp_min(1)
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            assert all(p.grad is None for p in model.parameters())
            if rank == 0 and (step % 500 == 0 or step == 50):
                dt = time.perf_counter() - t0
                print(json.dumps(dict(event='probe_train', epoch=epoch + 1, step=step, total_steps=len(train_loader), loss=float(loss), elapsed_s=round(dt, 1))), flush=True)

    yy, xx = torch.meshgrid(
        torch.arange(128, device=device, dtype=torch.float32) * 0.5 - 31.75,
        torch.arange(128, device=device, dtype=torch.float32) * 0.5 - 15.75,
        indexing='ij',
    )
    rr = torch.hypot(xx, yy)
    band_masks = [rr < 15.0, (rr >= 15.0) & (rr < 30.0), rr >= 30.0]

    stats = torch.zeros(17, device=device, dtype=torch.float64)
    probe.eval()
    with torch.no_grad():
        for item in val_loader:
            x, y = move(item, device)
            logits = probe(model.encode_bev(x))
            predicted = logits > 0
            pred_t20 = logits > -1.38629436  # p > 0.20 (diagnostic threshold for rare vehicle class)
            packed = y['semantics'].long()
            target = torch.stack((((packed >> 3) & 1), (packed & 1)), 1).bool()
            valid = torch.stack((torch.ones_like(y['has_valid_map']), y['has_valid_map']), 1).bool()[:, :, None, None]
            for c in (0, 1):
                stats[c * 2] += ((predicted[:, c] & target[:, c]) & valid[:, c]).sum()
                stats[c * 2 + 1] += ((predicted[:, c] | target[:, c]) & valid[:, c]).sum()
            for bi, bm in enumerate(band_masks):
                m = valid[:, 0] & bm[None]
                stats[4 + bi * 2] += ((predicted[:, 0] & target[:, 0]) & m).sum()
                stats[4 + bi * 2 + 1] += ((predicted[:, 0] | target[:, 0]) & m).sum()
            stats[10] += len(target)
            # Diagnostic p > 0.20 vehicle IoU overall & by distance
            stats[11] += ((pred_t20[:, 0] & target[:, 0]) & valid[:, 0]).sum()
            stats[12] += ((pred_t20[:, 0] | target[:, 0]) & valid[:, 0]).sum()
            for bi, bm in enumerate((band_masks[0], band_masks[2])):
                m = valid[:, 0] & bm[None]
                stats[13 + bi * 2] += ((pred_t20[:, 0] & target[:, 0]) & m).sum()
                stats[14 + bi * 2] += ((pred_t20[:, 0] | target[:, 0]) & m).sum()

    if world > 1:
        dist.all_reduce(stats)
    assert versions == {name: value._version for name, value in model.state_dict(keep_vars=True).items()}

    if rank == 0:
        v = stats.cpu().tolist()
        assert int(v[10]) == 18179
        result = dict(
            vehicle_iou=float(v[0] / max(v[1], 1.0)),
            drivable_iou=float(v[2] / max(v[3], 1.0)),
            vehicle_iou_lt15m=float(v[4] / max(v[5], 1.0)),
            vehicle_iou_15_30m=float(v[6] / max(v[7], 1.0)),
            vehicle_iou_gt30m=float(v[8] / max(v[9], 1.0)),
            vehicle_iou_p20=float(v[11] / max(v[12], 1.0)),
            vehicle_iou_p20_lt15m=float(v[13] / max(v[14], 1.0)),
            vehicle_iou_p20_gt30m=float(v[15] / max(v[16], 1.0)),
            train_epochs=2,
            train_stride=int(train_stride),
            train_samples_per_epoch=len(train_sub),
            val_samples=int(v[10]),
            trainable_parameters=514,
            model_frozen=True,
            elapsed_s=round(time.perf_counter() - t0, 1),
        )
        torch.save(dict(state_dict=probe_mod.state_dict(), meta=result), out / 'linear_probe.pth')
        (out / 'linear_probe.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
        return result
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'index', 'cache', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--probe', action='store_true', help='Run independent full-train frozen linear probe')
    p.add_argument('--probe-only', action='store_true', help='Skip paired diagnostics and run only frozen linear probe')
    p.add_argument('--probe-train-stride', type=int, default=1, help='Deterministic train stride for probe (1=full 85109)')
    p.add_argument('--depth-limit', type=int, default=200, help='Frames for depth distribution audit')
    p.add_argument('--device-id', type=int, default=0, help='Logical device index (0..3 -> physical 4..7) when world=1')
    a = p.parse_args()

    rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    from env.navsim.device_guard import initialize_guard

    initialize_guard()
    dev_idx = rank if world > 1 else a.device_id
    torch.cuda.set_device(dev_idx)
    device = torch.device('cuda', dev_idx)
    if world > 1:
        dist.init_process_group('nccl')

    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    cp = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    validate_visual_checkpoint(cp)
    cfg = cp['config']
    if cfg['arch_version'] != 'v2a' or cp['step'] != 21280 or cp['ema_updates'] != 21280:
        raise ValueError('Expected final uninterrupted V2-A/DirectE2E EMA')
    torch.backends.cuda.matmul.allow_tf32 = cfg['tf32_matmul']
    torch.backends.cudnn.allow_tf32 = cfg['tf32_cudnn']

    use_aux = bool(cfg.get('use_aux_heads', True))
    model = NavsimPlannerV2A(
        cfg['visual_config'],
        cp['ema']['planner_head.anchors_64_disp'],
        auxiliary=use_aux,
        scoring_mode=cfg.get('scoring_mode', 'expected_pdms'),
        num_quality=int(cfg.get('num_quality', 5)),
    )
    model.load_state_dict(cp['ema'], strict=True)
    del cp
    model = model.to(device).eval().requires_grad_(False)

    need_semantics = a.probe or a.probe_only or use_aux
    train, val = [
        NavtrainV2ADataset(a.index, os.environ['OPENSCENE_DATA_ROOT'], s, a.cache, include_aux=need_semantics)
        for s in ('train', 'val')
    ]

    summary = dict(checkpoint=str(a.checkpoint), checkpoint_sha256=digest(a.checkpoint), use_aux_heads=use_aux)
    if not a.probe_only:
        assert world == 1, 'Run paired diagnostics with world=1; use --probe-only with --nproc_per_node=4 for DDP probe'
        records = selected_tokens(a.index, val)
        token_file = a.out / 'tokens_1000.json'
        payload = json.dumps(records, indent=2) + '\n'
        if token_file.exists() and token_file.read_text() != payload:
            raise ValueError('Diagnostic token manifest changed')
        token_file.write_text(payload)
        summary['tokens_sha256'] = digest(token_file)
        paired_sum, depth_sum = paired_and_depth(model, val, records, a.out, device, depth_limit=a.depth_limit)
        summary['paired'] = paired_sum
        summary['depth_audit'] = depth_sum
        if use_aux:
            loader = DataLoader(Subset(val, [r['index'] for r in records]), batch_size=2, num_workers=4, prefetch_factor=2)
            summary['auxiliary'] = validate(model, loader, device, 1)

    if a.probe or a.probe_only:
        probe_res = frozen_probe(model, train, val, a.out, device, rank=rank, world=world, train_stride=a.probe_train_stride)
        if rank == 0:
            summary['probe'] = probe_res

    if rank == 0:
        out_name = 'probe_verified.json' if a.probe_only else 'verified.json'
        (a.out / out_name).write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
