"""Standalone DDP + EMA training and nuScenes validation for configs/e2e/nuscenes_base.json."""
import argparse
import contextlib
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry
from mmdet3d.models.fbbev.planner_head.nuscenes_e2e_losses import total_losses
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner
from env.e2e.nuscenes_data import NuScenesE2EDataset


def _move(batch, device):
    return [{k: v.to(device, non_blocking=True) for k, v in group.items()} for group in batch]


def _update_ema(ema, model, decay):
    with torch.no_grad():
        for e, m in zip(ema.parameters(), model.parameters()):
            e.mul_(decay).add_(m, alpha=1.0 - decay)
        for e, m in zip(ema.buffers(), model.buffers()):
            e.copy_(m)


def _traj_dist(xy, valid=None):
    disp = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1])).norm(dim=-1)
    if valid is not None:
        disp = disp * valid.to(disp)
    return disp.sum()


def _log_jsonl(out_dir, **record):
    with (out_dir / 'metrics.jsonl').open('a') as f:
        f.write(json.dumps(record, allow_nan=False) + '\n')


@torch.no_grad()
def validate(model, loader, device, world, limit=0):
    model.eval()
    acc = torch.zeros(20, device=device, dtype=torch.float64)
    for step, item in enumerate(loader):
        x, y = _move(item, device)
        o = model(x, return_details=True, probe=True)
        poses = o['poses']
        gt = y['target'][..., :2]
        valid = y['fut_valid'].bool()
        complete = valid.all(-1)

        err = (poses[..., :2] - gt).norm(dim=-1)
        if complete.any():
            ec = err[complete]
            l2_1 = ec[:, :2].mean(-1).sum()
            l2_2 = ec[:, :4].mean(-1).sum()
            l2_3 = ec[:, :6].mean(-1).sum()
            acc[0] += l2_1
            acc[1] += l2_2
            acc[2] += l2_3
            acc[3] += (l2_1 + l2_2 + l2_3) / 3.0
            modes = (o['layers'][-1]['traj'][complete] - gt[complete, None]).norm(dim=-1).mean(-1).min(-1).values
            acc[4] += modes.sum()
            acc[5] += complete.sum()

            geo = safety_geometry(
                poses[complete, None, :, :2],
                valid[complete],
                y['future_boxes'][complete],
                y['future_valid'][complete],
                y['sdf'][complete],
                y['has_valid_map'][complete],
                exempt_stopped=False,
                path_heading=poses[complete, None, :, 2],
            )
            acc[6] += (~geo['nc'][:, 0]).sum()
            acc[7] += (geo['dac'][:, 0] & geo['dac_valid'][:, 0]).sum()
            acc[8] += geo['dac_valid'][:, 0].sum()

        acc[9] += _traj_dist(poses[..., :2], valid)
        acc[10] += _traj_dist(gt, valid)
        acc[11] += len(gt)

        pred_seg = o['aux']['seg'].sigmoid() > 0.5
        packed = y['semantics'].long()
        for j, ch in enumerate((3, 0)):
            gt_s = ((packed >> ch) & 1).bool()
            vm = torch.ones(len(gt_s), device=device, dtype=torch.bool) if ch == 3 else y['has_valid_map'].bool()
            acc[12 + j * 2] += ((pred_seg[:, ch] & gt_s) & vm[:, None, None]).sum()
            acc[13 + j * 2] += ((pred_seg[:, ch] | gt_s) & vm[:, None, None]).sum()

        hm = o['aux']['det']['heatmap'][:, 0].sigmoid()
        peaks = hm.eq(torch.nn.functional.max_pool2d(hm[:, None], 3, 1, 1)[:, 0]) & (hm > 0.1)
        for b in range(len(gt)):
            mask = y['det_valid_mask'][b].bool() & (y['det_boxes'][b, :, 9] == 0)
            gt_b = y['det_boxes'][b, mask]
            scores, indices = (hm[b] * peaks[b]).flatten().topk(48)
            indices = indices[scores > 0.1]
            yx = torch.stack((indices // 128, indices % 128), -1)
            if len(gt_b) and len(yx):
                off = o['aux']['det']['offset'][b, :, yx[:, 0], yx[:, 1]].T
                xy = (yx.flip(-1) + off) * 0.5 + gt_b.new_tensor([-16.0, -32.0])
                dist_m = torch.cdist(gt_b[:, :2], xy)
                nearest = dist_m.argmin(-1)
                hit = dist_m.min(-1).values <= 2.0
                acc[16] += hit.sum()
                vel = o['aux']['det']['vel'][b, :, yx[nearest, 0], yx[nearest, 1]].T
                acc[18] += (vel[hit] - gt_b[hit, 7:9]).norm(dim=-1).sum()
                acc[19] += hit.sum()
            acc[17] += len(gt_b)
        if limit and step + 1 >= limit:
            break

    if world > 1:
        dist.all_reduce(acc)
    v = acc.cpu().tolist()
    c_n = max(v[5], 1.0)
    return dict(
        l2_1s=v[0] / c_n,
        l2_2s=v[1] / c_n,
        l2_3s=v[2] / c_n,
        avg_l2=v[3] / c_n,
        minade_3s=v[4] / c_n,
        complete_samples=int(v[5]),
        total_samples=int(v[11]),
        collision_rate=v[6] / c_n,
        dac_rate=v[7] / max(v[8], 1.0),
        progress_ratio=v[9] / max(v[10], 1e-6),
        vehicle_iou=v[12] / max(v[13], 1.0),
        drivable_iou=v[14] / max(v[15], 1.0),
        vehicle_center_recall=v[16] / max(v[17], 1.0),
        vehicle_speed_error=v[18] / max(v[19], 1.0),
    )


def _lr_scale(step, warmup, total, min_ratio):
    if step < warmup:
        return float(step + 1) / float(max(warmup, 1))
    progress = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--nuimages', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-steps', type=int, default=0, help='Optional optimizer step cap for smoke tests')
    p.add_argument('--val-limit', type=int, default=0, help='Optional validation batch cap for smoke tests')
    p.add_argument('--resume', type=Path, default=None)
    args = p.parse_args()

    cfg = json.loads(args.config.read_text())
    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))
    local = int(os.getenv('LOCAL_RANK', '0'))
    if world == 4 and os.getenv('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise ValueError('Formal 4-PPU runs must select physical PPU 4,5,6,7 via env/e2e/launch.sh')

    from env.navsim.device_guard import initialize_guard
    device_proof = initialize_guard()
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')

    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    seed = int(cfg.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        lock = (args.out / 'run.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and (args.out / 'metrics.jsonl').exists():
            raise FileExistsError(f'Refusing to overwrite existing run in {args.out}')
    if world > 1:
        dist.barrier()

    train_ds = NuScenesE2EDataset(args.data_root, args.cache, split='train', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    val_ds = NuScenesE2EDataset(args.data_root, args.cache, split='val', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    per_dev = int(cfg['per_device_batch_size'])
    global_bs = int(cfg['global_batch_size'])
    accum = max(1, global_bs // (per_dev * world))
    if per_dev * world * accum != global_bs and args.max_steps == 0:
        raise ValueError(f'per_dev({per_dev}) * world({world}) * accum({accum}) != global_bs({global_bs})')

    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, seed=seed) if world > 1 else None
    loader_kw = dict(
        batch_size=per_dev,
        num_workers=int(cfg['workers']),
        pin_memory=True,
        persistent_workers=int(cfg['workers']) > 0,
    )
    if int(cfg['workers']) > 0:
        loader_kw['prefetch_factor'] = int(cfg.get('prefetch_factor', 2))
    train_loader = DataLoader(train_ds, sampler=sampler, shuffle=(sampler is None), drop_last=False, **loader_kw)
    val_loader = DataLoader(val_ds, sampler=range(rank, len(val_ds), world), **loader_kw)

    anchors = torch.from_numpy(np.load(args.cache / 'anchors_64_disp.npy'))
    model = NuScenesE2EPlanner(args.config, anchors, auxiliary=True)
    init_info = model.load_nuimages(args.nuimages)
    model = model.to(device)
    net = DDP(model, device_ids=[local]) if world > 1 else model
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    param_groups = [
        dict(params=[p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')], lr=cfg['lr']),
        dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad], lr=cfg['backbone_lr']),
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(cfg['weight_decay']))

    start_epoch = 0
    step = 0
    ema_updates = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model'], strict=True)
        ema.load_state_dict(ckpt['ema'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = int(ckpt['epoch'])
        step = int(ckpt['step'])
        ema_updates = int(ckpt['ema_updates'])

    epochs = int(cfg['epochs'])
    updates_per_epoch = math.ceil(len(train_loader) / accum)
    total_updates = args.max_steps if args.max_steps > 0 else epochs * updates_per_epoch
    writer = SummaryWriter(log_dir=str(args.out / 'tb'), flush_secs=30) if rank == 0 else None

    if rank == 0:
        (args.out / 'resolved_config.json').write_text(json.dumps(cfg, indent=2) + '\n')
        _log_jsonl(
            args.out,
            event='start',
            world=world,
            per_device_batch=per_dev,
            accum=accum,
            train_samples=len(train_ds),
            val_samples=len(val_ds),
            updates_per_epoch=updates_per_epoch,
            total_updates=total_updates,
            initialization=init_info,
            device_proof=device_proof,
        )

    loss_keys = ('total', 'plan', 'det', 'seg', 'im_reg', 'im_cls', 'distill', 'coll', 'road', 'subscore')
    stop_now = False
    for epoch in range(start_epoch, epochs):
        if stop_now:
            break
        net.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        torch.manual_seed(seed + epoch * world + rank)

        optimizer.zero_grad(set_to_none=True)
        micro = 0
        t_iter = time.perf_counter()
        acc_losses = torch.zeros(len(loss_keys), device=device, dtype=torch.float64)
        acc_prog = torch.zeros(2, device=device, dtype=torch.float64)

        for batch_idx, item in enumerate(train_loader):
            x, y = _move(item, device)
            is_last_batch = (batch_idx + 1) == len(train_loader)
            sync_step = ((micro + 1) == accum) or is_last_batch
            ctx = contextlib.nullcontext() if (world == 1 or sync_step) else net.no_sync()
            with ctx:
                out = net(x, return_details=True)
                parts = total_losses(out, y, x, cfg)
                loss = parts['total'] / float(accum if not is_last_batch else (micro + 1))

                finite = torch.tensor(1 if torch.isfinite(loss) else 0, device=device, dtype=torch.int32)
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if int(finite.item()) == 0:
                    if rank == 0:
                        _log_jsonl(args.out, event='stop', reason='nonfinite_loss', epoch=epoch + 1, step=step)
                    raise FloatingPointError(f'Nonfinite loss at epoch {epoch + 1} step {step}')
                loss.backward()

            for k_i, k_name in enumerate(loss_keys):
                acc_losses[k_i] += parts[k_name].detach().double()
            acc_prog[0] += _traj_dist(out['poses'].detach()[..., :2], y['fut_valid']).double()
            acc_prog[1] += _traj_dist(y['target'][..., :2], y['fut_valid']).double()
            micro += 1

            if sync_step:
                scale = _lr_scale(step, int(cfg['warmup_steps']), total_updates, float(cfg['minimum_lr_ratio']))
                optimizer.param_groups[0]['lr'] = float(cfg['lr']) * scale
                optimizer.param_groups[1]['lr'] = float(cfg['backbone_lr']) * scale

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip'])))
                g_ok = torch.tensor(1 if math.isfinite(grad_norm) else 0, device=device, dtype=torch.int32)
                if world > 1:
                    dist.all_reduce(g_ok, op=dist.ReduceOp.MIN)
                if int(g_ok.item()) == 0:
                    if rank == 0:
                        _log_jsonl(args.out, event='stop', reason='nonfinite_grad', epoch=epoch + 1, step=step)
                    raise FloatingPointError(f'Nonfinite grad_norm at epoch {epoch + 1} step {step}')

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _update_ema(ema, model, float(cfg['ema_decay']))
                step += 1
                ema_updates += 1

                if world > 1:
                    dist.all_reduce(acc_losses)
                    dist.all_reduce(acc_prog)
                avg_l = (acc_losses / float(micro * world)).cpu().tolist()
                prog_ratio = float(acc_prog[0].item() / max(acc_prog[1].item(), 1e-6))
                dt = time.perf_counter() - t_iter

                if rank == 0 and (step <= 10 or step % 20 == 0 or step == total_updates):
                    rec = dict(
                        event='update',
                        epoch=epoch + 1,
                        step=step,
                        grad_norm=grad_norm,
                        lr_head=optimizer.param_groups[0]['lr'],
                        lr_backbone=optimizer.param_groups[1]['lr'],
                        progress_ratio=prog_ratio,
                        iter_time=dt,
                        allocated_mib=torch.cuda.max_memory_allocated(device) / (1024**2),
                        **{k: v for k, v in zip(loss_keys, avg_l)},
                    )
                    _log_jsonl(args.out, **rec)
                    if writer is not None:
                        for k, v in zip(loss_keys, avg_l):
                            writer.add_scalar(f'train/{k}', v, step)
                        writer.add_scalar('train/grad_norm', grad_norm, step)
                        writer.add_scalar('train/progress_ratio', prog_ratio, step)
                    print(
                        f'[ep {epoch+1:02d} step {step:05d}] loss={avg_l[0]:.3f} plan={avg_l[1]:.3f} '
                        f'det={avg_l[2]:.3f} seg={avg_l[3]:.3f} prog={prog_ratio:.3f} gnorm={grad_norm:.1f} dt={dt:.2f}s',
                        flush=True,
                    )

                micro = 0
                acc_losses.zero_()
                acc_prog.zero_()
                t_iter = time.perf_counter()

                if args.max_steps > 0 and step >= args.max_steps:
                    stop_now = True
                    break

        val_metrics = validate(ema, val_loader, device, world, limit=args.val_limit)
        if rank == 0:
            _log_jsonl(args.out, event='epoch', epoch=epoch + 1, step=step, ema_updates=ema_updates, **val_metrics)
            if writer is not None:
                for k, v in val_metrics.items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar(f'val/{k}', v, step)
            ckpt = dict(
                model=model.state_dict(),
                ema=ema.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch + 1,
                step=step,
                ema_updates=ema_updates,
                config=cfg,
                val_metrics=val_metrics,
            )
            torch.save(ckpt, args.out / f'epoch_{epoch + 1}.pth')
            print(
                f'[VAL ep {epoch+1:02d}] avgL2={val_metrics["avg_l2"]:.4f} '
                f'(1s={val_metrics["l2_1s"]:.3f} 2s={val_metrics["l2_2s"]:.3f} 3s={val_metrics["l2_3s"]:.3f}) '
                f'minADE={val_metrics["minade_3s"]:.4f} CR={val_metrics["collision_rate"]*100:.2f}% '
                f'DAC={val_metrics["dac_rate"]*100:.2f}% prog={val_metrics["progress_ratio"]:.3f} '
                f'vehIoU={val_metrics["vehicle_iou"]:.3f} drvIoU={val_metrics["drivable_iou"]:.3f}',
                flush=True,
            )

        if args.max_steps == 0 and (epoch + 1) >= 2 and val_metrics['progress_ratio'] < 0.60:
            if rank == 0:
                _log_jsonl(args.out, event='stop', reason='low_val_progress', epoch=epoch + 1, progress_ratio=val_metrics['progress_ratio'])
            break

    if rank == 0:
        if writer is not None:
            writer.close()
        (args.out / 'completed.json').write_text(json.dumps(dict(step=step, ema_updates=ema_updates), indent=2) + '\n')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
