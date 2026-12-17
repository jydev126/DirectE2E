"""DirectE2E V4-B training & 100-step sanity gate for RTX 5090 (CUDA + NCCL + BF16/FP32)."""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from env.e2e.v3_data import read, save, sha
from env.e2e.v3_val import geometric_summary
from env.e2e.v4_data import V4Dataset
from env.e2e.v4b_runtime import setup_5090, build_v4b, move, training_forward_v4b
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import geometric_targets

KEYS = ('depth', 'rec', 'road', 'veh', 'smooth', 'scorer')
DIAG_KEYS = (
    'loss_road_step',
    'loss_road_min',
    'loss_road_rank',
    'loss_ch_imit',
    'road_step_mae_all',
    'road_step_mae_boundary',
    'road_min_mae',
    'main_viol_rate',
    'cf_viol_rate',
    'road_geom_auroc',
)


@torch.no_grad()
def update_ema(ema, model, decay: float):
    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for b_ema, b in zip(ema.buffers(), model.buffers()):
        b_ema.copy_(b)


def epoch_indices(n: int, epoch: int, rank: int, world: int, batch: int):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(epoch)).tolist()
    order += order[:(-n) % (world * batch)]
    return order[rank::world]


def lr_factor(step: int, total: int, cfg: dict) -> float:
    warm = cfg['warmup_steps']
    low = cfg['minimum_lr_ratio']
    if step < warm:
        return (step + 1) / warm
    return low + (1.0 - low) * (1.0 + math.cos(math.pi * (step - warm) / (total - warm - 1))) / 2.0


def branch_bev_grad_norms(weighted: dict, sc_parts: dict, out: dict, cfg: dict, world: int) -> dict[str, float]:
    """Compute DDP-averaged gradient norms w.r.t. shared BEV feature (and depth for depth branch)."""
    w_sc = float(cfg['loss_weights']['scorer'])
    planner_total = weighted['rec'] + weighted['road'] + weighted['veh'] + weighted['smooth']
    targets = dict(
        road_scorer=(w_sc * sc_parts['road_scorer'], out['bev']),
        ch_imit_scorer=(w_sc * sc_parts['ch_imit'], out['bev']),
        planner_total=(planner_total, out['bev']),
        rec=(weighted['rec'], out['bev']),
        planner_road=(weighted['road'], out['bev']),
        planner_veh=(weighted['veh'], out['bev']),
        planner_smooth=(weighted['smooth'], out['bev']),
        scorer_total=(weighted['scorer'], out['bev']),
        depth=(weighted['depth'], out['depth']),
    )
    names = list(targets.keys())
    sq = []
    for k in names:
        loss_t, act = targets[k]
        g, = torch.autograd.grad(loss_t, act, retain_graph=True, allow_unused=True)
        if g is None:
            sq.append(torch.zeros((), device=act.device, dtype=torch.float32))
        else:
            sq.append(g.detach().float().square().sum())
    vec = torch.stack(sq)
    if world > 1:
        dist.all_reduce(vec)
    res = vec.sqrt() / world
    if not torch.isfinite(res).all():
        raise FloatingPointError(f'Nonfinite branch gradient norms: {dict(zip(names, res.tolist()))}')
    return dict(zip(names, res.tolist()))


@torch.no_grad()
def run_blind_test(model, cfg: dict, device: torch.device, num_frames: int = 32) -> dict:
    """Measure max trajectory shift under zeroed images and zeroed BEV on real val frames."""
    model.eval()
    val = V4Dataset(cfg, 'val')
    loader = DataLoader(val, batch_size=8, sampler=list(range(min(num_frames, len(val)))), num_workers=2)
    use_amp = bool(cfg.get('amp', False))
    amp_dtype = torch.bfloat16 if cfg.get('amp_dtype', 'bf16') == 'bf16' else torch.float16

    img_max_shift = 0.0
    img_shifts = []
    img_changed = 0
    bev_max_shift = 0.0
    bev_shifts = []
    bev_changed = 0
    total_frames = 0

    for batch in loader:
        x, _ = move(batch, device)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            normal = model(x, return_details=True)
            x_zero_img = dict(x, images=torch.zeros_like(x['images']))
            blind_img = model(x_zero_img, return_details=True)
            zero_bev = torch.zeros_like(normal['bev'])
            blind_bev = model.planner_head(zero_bev, x['ego_status'], x['command'])

        p_norm = normal['poses'].float()[..., :2]
        p_img = blind_img['poses'].float()[..., :2]
        p_bev = blind_bev['poses'].float()[..., :2]

        d_img = (p_norm - p_img).norm(dim=-1)  # [B, 8]
        d_bev = (p_norm - p_bev).norm(dim=-1)  # [B, 8]

        img_max_shift = max(img_max_shift, float(d_img.max().item()))
        bev_max_shift = max(bev_max_shift, float(d_bev.max().item()))
        img_shifts.append(d_img.mean(dim=-1).cpu().numpy())
        bev_shifts.append(d_bev.mean(dim=-1).cpu().numpy())
        img_changed += int((normal['selected'] != blind_img['selected']).sum().item())
        bev_changed += int((normal['selected'] != blind_bev['selected']).sum().item())
        total_frames += int(len(p_norm))

    return dict(
        frames=total_frames,
        zero_image_max_disp_m=img_max_shift,
        zero_image_mean_ade_m=float(np.concatenate(img_shifts).mean()),
        zero_image_sel_changed_frames=img_changed,
        zero_bev_max_disp_m=bev_max_shift,
        zero_bev_mean_ade_m=float(np.concatenate(bev_shifts).mean()),
        zero_bev_sel_changed_frames=bev_changed,
    )


@torch.no_grad()
def validate_v4b(model, loader, device, epoch: int, out_dir: Path, weight_sha: str, cfg: dict):
    model.eval()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    use_amp = bool(cfg.get('amp', False))
    amp_dtype = torch.bfloat16 if cfg.get('amp_dtype', 'bf16') == 'bf16' else torch.float16

    path = Path(out_dir) / f'epoch_{epoch}'
    path.mkdir(parents=True, exist_ok=True)
    buffers = []
    for batch in loader:
        x, y = move(batch, device)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            pred = model(x, return_details=True)
        poses = pred['layers'][-1]['poses'].float()
        safe = geometric_targets(pred['layers'][-1], y, x['ego_status'])
        ade = (poses[..., :2] - y['target'].float()[:, None, :, :2]).norm(dim=-1).mean(-1)
        data = dict(
            index=y['index'],
            z_control=pred['layers'][-1]['z'].float(),
            poses=poses,
            ego=x['ego_status'].float(),
            y=safe.float(),
            ade=ade.float(),
            road_M_hat=pred['road_M_hat'].float(),
            road_m_hat=pred['road_m_hat'].float(),
        )
        for k in ('selected', 'z_safe', 'z_im', 'fixed', 'log_im', 'progress', 'score', 'jerk_norm'):
            data[k] = pred[k].float() if pred[k].is_floating_point() else pred[k]
        buffers.append({k: v.cpu().numpy() for k, v in data.items()})

    parts = {k: np.concatenate([r[k] for r in buffers]) for k in buffers[0]}
    if not all(np.isfinite(a).all() for a in parts.values()):
        raise FloatingPointError('Nonfinite val predictions')
    np.savez(path / f'rank{rank}.npz', **parts)
    if dist.is_initialized():
        dist.barrier()

    summary = None
    if rank == 0:
        shards = []
        for i in range(world):
            with np.load(path / f'rank{i}.npz') as f:
                shards.append(dict(f))
        v = {k: np.concatenate([s[k] for s in shards]) for k in parts}
        order = v['index'].argsort()
        v = {k: a[order] for k, a in v.items()}
        np.savez(path / 'candidates.npz', tokens=np.asarray(loader.dataset.tokens), **v)
        summary = dict(
            epoch=epoch,
            checkpoint_sha256=weight_sha,
            candidates_sha256=sha(path / 'candidates.npz'),
            **geometric_summary(v),
        )
        save(path / 'geometry.json', summary)
        for i in range(world):
            (path / f'rank{i}.npz').unlink()
    if dist.is_initialized():
        dist.barrier()
    return summary


def train(args):
    cfg = read(args.config)
    device, proof = setup_5090(
        deterministic=cfg.get('deterministic', True),
        tf32=cfg.get('tf32_matmul', True),
        seed=cfg.get('seed', 0),
    )

    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=15), device_id=device)
        rank, world = dist.get_rank(), dist.get_world_size()

    global_bs = int(cfg['global_batch_size'])
    assert global_bs % world == 0, f'global_batch_size={global_bs} not divisible by world={world}'
    per_gpu_bs = global_bs // world

    probe = args.stage == 'gate'
    out_dir = Path(cfg['work_dir']) / ('gate_100' if probe else 'train')
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'tb').mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    save(out_dir / f'device_rank{rank}.json', proof)

    writer = SummaryWriter(log_dir=str(out_dir / 'tb')) if rank == 0 else None
    stream = (out_dir / 'iterations.jsonl').open('w', buffering=1) if rank == 0 else None

    trainset = V4Dataset(cfg, 'train')
    indices = epoch_indices(len(trainset), 0, rank, world=world, batch=per_gpu_bs)
    loader_kw = dict(
        batch_size=per_gpu_bs,
        num_workers=cfg['workers'],
        persistent_workers=cfg['workers'] > 0,
        prefetch_factor=cfg['prefetch_factor'] if cfg['workers'] > 0 else None,
        pin_memory=True,
    )
    loader = DataLoader(trainset, sampler=indices, **loader_kw)
    if not probe:
        valset = V4Dataset(cfg, 'val')
        val_loader = DataLoader(valset, sampler=range(rank, len(valset), world), **loader_kw)

    model = build_v4b(cfg, args.nuimages).to(device)
    ddp = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    groups = [
        dict(params=[p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')]),
        dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad]),
    ]
    opt = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    max_steps = cfg['epochs'] * len(loader)
    rows = []
    step = 0
    if world > 1:
        dist.barrier()

    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(cfg['epochs']):
        indices[:] = epoch_indices(len(trainset), epoch, rank, world=world, batch=per_gpu_bs)
        torch.manual_seed(epoch * world + rank)
        ddp.train()
        torch.cuda.synchronize(device)
        start = time.perf_counter()

        for batch in loader:
            x, y = move(batch, device)
            pred, raw, weighted, sc_parts, sc_metrics = training_forward_v4b(ddp, model, x, y, cfg)
            total = sum(weighted.values())

            stats = torch.stack([total.detach().float(), *[raw[k].detach().float() for k in KEYS]])
            diag_vec = torch.tensor([sc_metrics[k] for k in DIAG_KEYS], device=device, dtype=torch.float32)
            if world > 1:
                dist.all_reduce(stats)
                stats /= world
                dist.all_reduce(diag_vec)
                diag_vec /= world

            if not torch.isfinite(stats).all() or not torch.isfinite(diag_vec).all():
                raise FloatingPointError(f'Nonfinite loss/diag at step {step + 1}: {stats.tolist()}')

            extra = 0.0
            bev_grads = {}
            if probe and (step + 1) >= 50 and ((step + 1) % 5 == 0):
                torch.cuda.synchronize(device)
                tic = time.perf_counter()
                bev_grads = branch_bev_grad_norms(weighted, sc_parts, pred, cfg, world)
                torch.cuda.synchronize(device)
                extra = time.perf_counter() - tic

            total.backward()
            missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f'Disconnected parameters: {missing}')

            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Nonfinite grad norm at step {step + 1}')

            factor = lr_factor(step, max_steps, cfg)
            for group, key in zip(opt.param_groups, ('lr', 'backbone_lr')):
                group['lr'] = cfg[key] * factor
            opt.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema, model, cfg['ema_decay'])
            step += 1

            torch.cuda.synchronize(device)
            duration = time.perf_counter() - start
            timing = torch.tensor(
                [
                    duration,
                    duration - extra,
                    extra,
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                    torch.cuda.max_memory_reserved(device) / (1024 ** 2),
                ],
                device=device,
                dtype=torch.float32,
            )
            if world > 1:
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)

            if rank == 0:
                dt, prod, diag_t, alloc_mib, res_mib = timing.tolist()
                losses = dict(zip(KEYS, stats[1:].tolist()))
                diags = dict(zip(DIAG_KEYS, diag_vec.tolist()))
                record = dict(
                    timestamp=time.time(),
                    epoch=epoch + 1,
                    update=step,
                    lr=opt.param_groups[0]['lr'],
                    total=float(stats[0].item()),
                    losses=losses,
                    road_diag=diags,
                    grad_preclip=float(norm.item()),
                    bev_grads=bev_grads,
                    step_seconds=dt,
                    production_seconds=prod,
                    probe_seconds=diag_t,
                    allocated_mib=alloc_mib,
                    reserved_mib=res_mib,
                )
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                if probe:
                    rows.append(record)
                if probe or step % 20 == 0:
                    for k, v in dict(**losses, total=record['total'], lr=record['lr'], grad=record['grad_preclip']).items():
                        writer.add_scalar('train/' + k, v, step)
                    for k, v in diags.items():
                        writer.add_scalar('train/' + k, v, step)
                    for k, v in bev_grads.items():
                        writer.add_scalar('grad_bev/' + k, v, step)
                if step <= 2 or step % 20 == 0 or (probe and step == args.max_steps):
                    print(
                        f'[step {step:4d}] total={record["total"]:.3f} '
                        f'L_step={diags["loss_road_step"]:.4f} L_min={diags["loss_road_min"]:.4f} '
                        f'L_rank={diags["loss_road_rank"]:.4f} mae_bnd={diags["road_step_mae_boundary"]:.4f} '
                        f'auroc={diags["road_geom_auroc"]:.4f} main_v={diags["main_viol_rate"]:.3f} '
                        f'cf_v={diags["cf_viol_rate"]:.3f} dt={prod:.3f}s vram={alloc_mib:.0f}MiB',
                        flush=True,
                    )

            del pred, raw, weighted, sc_parts, total, batch, x, y
            if probe and step >= args.max_steps:
                break
            start = time.perf_counter()

        if world > 1:
            dist.barrier()

        if probe:
            blind = None
            if rank == 0:
                blind = run_blind_test(ema, cfg, device, num_frames=32)
                # Aggregate Stage 1 summary
                def win5(arr):
                    a = np.asarray(arr, dtype=np.float64)
                    if len(a) >= 100:
                        return a[:100].reshape(5, 20).mean(axis=1).tolist()
                    return [float(a.mean())]

                grad_rows = [r['bev_grads'] for r in rows if r['bev_grads']]
                grad_mean = (
                    {k: float(np.mean([g[k] for g in grad_rows])) for k in grad_rows[0]}
                    if grad_rows else {}
                )
                prod_times = [r['production_seconds'] for r in rows[10:]] if len(rows) > 10 else [r['production_seconds'] for r in rows]
                summary = dict(
                    updates=step,
                    world_size=world,
                    per_gpu_batch_size=per_gpu_bs,
                    amp=bool(cfg.get('amp', False)),
                    amp_dtype=cfg.get('amp_dtype', 'fp32'),
                    finite=True,
                    total_loss_windows=win5([r['total'] for r in rows]),
                    loss_road_step_windows=win5([r['road_diag']['loss_road_step'] for r in rows]),
                    loss_road_min_windows=win5([r['road_diag']['loss_road_min'] for r in rows]),
                    loss_road_rank_windows=win5([r['road_diag']['loss_road_rank'] for r in rows]),
                    mae_boundary_windows=win5([r['road_diag']['road_step_mae_boundary'] for r in rows]),
                    mae_all_windows=win5([r['road_diag']['road_step_mae_all'] for r in rows]),
                    mae_min_windows=win5([r['road_diag']['road_min_mae'] for r in rows]),
                    main_viol_rate_mean=float(np.mean([r['road_diag']['main_viol_rate'] for r in rows])),
                    cf_viol_rate_mean=float(np.mean([r['road_diag']['cf_viol_rate'] for r in rows])),
                    road_geom_auroc_last20=float(np.mean([r['road_diag']['road_geom_auroc'] for r in rows[-20:]])),
                    bev_grad_norm_mean=grad_mean,
                    road_to_ch_imit_grad_ratio=(
                        grad_mean['road_scorer'] / max(grad_mean['ch_imit_scorer'], 1e-12)
                        if grad_mean else 0.0
                    ),
                    road_to_planner_grad_ratio=(
                        grad_mean['road_scorer'] / max(grad_mean['planner_total'], 1e-12)
                        if grad_mean else 0.0
                    ),
                    blind_test=blind,
                    mean_step_seconds=float(np.mean(prod_times)),
                    median_step_seconds=float(np.median(prod_times)),
                    est_12ep_hours=float(np.mean(prod_times) * len(loader) * cfg['epochs'] / 3600.0),
                    peak_allocated_mib=max(r['allocated_mib'] for r in rows),
                    peak_reserved_mib=max(r['reserved_mib'] for r in rows),
                )
                save(out_dir / 'summary.json', summary)
                writer.flush()
                print('=== STAGE 1 GATE SUMMARY ===', flush=True)
                print(json.dumps(summary, indent=2), flush=True)
            if world > 1:
                dist.barrier()
            break

        # Stage 2: save checkpoint & validate
        if world > 1:
            for buf in ema.buffers():
                dist.broadcast(buf, 0)
        ep = epoch + 1
        ckpt_path = out_dir / f'epoch_{ep}.pth'
        digest = None
        if rank == 0:
            tmp = ckpt_path.with_suffix('.partial')
            torch.save(
                dict(
                    config=cfg,
                    model=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    epoch=ep,
                    ema_updates=step,
                ),
                tmp,
            )
            tmp.replace(ckpt_path)
            digest = sha(ckpt_path)
            save(ckpt_path.with_suffix('.json'), dict(epoch=ep, step=step, sha256=digest))
        if world > 1:
            dist.barrier()
        if ep in cfg['val_epochs']:
            metrics = validate_v4b(ema, val_loader, device, ep, Path(cfg['eval_dir']), digest or '', cfg)
            if rank == 0 and metrics is not None:
                print(json.dumps(metrics), flush=True)
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar('val/' + k, v, step)
                writer.flush()

    if rank == 0:
        writer.close()
        stream.close()
        if not probe:
            save(out_dir / 'completed.json', dict(epoch=cfg['epochs'], updates=step, ema_updates=step))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--nuimages', type=Path, required=True)
    p.add_argument('--stage', choices=('gate', 'train'), required=True)
    p.add_argument('--max-steps', type=int, default=100)
    train(p.parse_args())
