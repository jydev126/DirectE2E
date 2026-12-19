"""100-step NCCL gate for V4-A BN-fixed frozen ConvNeXt-Small (fresh init, PPU 4-7)."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('a', 'gate')
    raise SystemExit(0)

import copy
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.v3_data import read, save
from env.e2e.v4_gate import KEYS, trend
from env.e2e.v4_runtime import move, setup, training_forward
from env.e2e.v4_train import epoch_indices, rate
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_gate import blind, norm
from env.e2e.v4a_runtime import build, config, optimizer
from env.navsim.device_guard import verify_device_nodes
from env.navsim.train import update_ema
from env.navsim.training_monitor import TrainingMonitor
from mmdet3d.models.navsim_planner_v4a import SplitBatchNorm2d

OUT = Path('work_dirs/e2e/navsim_v4a_bnfix_frozen/gate_100')
STEPS = 100


def grad_groups(model):
    return {
        'fpn': list(model.img_neck.parameters()),
        'depth_net': list(model.depth_net.parameters()),
        'planner': [p for n, p in model.planner_head.named_parameters() if not n.startswith('scorer.')],
        'scorer': list(model.planner_head.scorer.parameters()),
    }


@torch.no_grad()
def inspect_bn_se(model, batches, device):
    """Run eval-mode BN1d(27), SE saturation, and SplitBatchNorm2d drift diagnostics."""
    model.eval()
    bn = model.depth_net.bn
    rm = bn.running_mean.detach().cpu().double()
    rv = bn.running_var.detach().cpu().double()
    rstd = torch.sqrt(rv + bn.eps)

    zf_list, z7_list = [], []
    se_gates = {'depth_se': [], 'context_se': []}

    target_layers = {
        'global_avg_pool.2': model.depth_net.depth_conv[3].global_avg_pool[2],
        'aspp4.bn': model.depth_net.depth_conv[3].aspp4.bn,
    }
    bn2d_acc = {
        lname: {
            b: {'sum': torch.zeros(getattr(mod, b).num_features, dtype=torch.float64),
                'sq': torch.zeros(getattr(mod, b).num_features, dtype=torch.float64),
                'n': 0}
            for b in ('front', 'other')
        }
        for lname, mod in target_layers.items()
    }

    hooks = []

    def bn1d_h(m, inp, out):
        x = inp[0].detach().cpu().double().view(-1, 8, 27)
        z = (x - rm) / rstd
        zf_list.append(z[:, :1].reshape(-1, 27))
        z7_list.append(z[:, 1:].reshape(-1, 27))

    hooks.append(bn.register_forward_hook(bn1d_h))
    hooks.append(model.depth_net.depth_se.gate.register_forward_hook(
        lambda m, i, o: se_gates['depth_se'].append(o.detach().cpu().flatten(1))))
    hooks.append(model.depth_net.context_se.gate.register_forward_hook(
        lambda m, i, o: se_gates['context_se'].append(o.detach().cpu().flatten(1))))

    for lname, mod in target_layers.items():
        for b in ('front', 'other'):
            sub = getattr(mod, b)
            def make_h(ln, br):
                def h(m, inp, out):
                    x = inp[0].detach().double()
                    a = bn2d_acc[ln][br]
                    a['sum'] += x.sum(dim=(0, 2, 3)).cpu()
                    a['sq'] += (x * x).sum(dim=(0, 2, 3)).cpu()
                    a['n'] += x.shape[0] * x.shape[2] * x.shape[3]
                return h
            hooks.append(sub.register_forward_hook(make_h(lname, b)))

    for x in batches:
        _ = model(x, return_details=False)

    for h in hooks:
        h.remove()

    zf = torch.cat(zf_list, dim=0)
    z7 = torch.cat(z7_list, dim=0)
    bn1d_report = {
        'num_batches_tracked': int(bn.num_batches_tracked.item()),
        'front_max_abs_z': float(zf.abs().max().item()),
        'other_max_abs_z': float(z7.abs().max().item()),
        'dims': {
            name: {
                'front_z_mean': float(zf[:, idx].mean().item()),
                'front_z_max': float(zf[:, idx].abs().max().item()),
                'other_z_mean': float(z7[:, idx].mean().item()),
                'other_z_max': float(z7[:, idx].abs().max().item()),
            }
            for idx, name in [(0, 'fx'), (1, 'fy'), (2, 'cx'), (3, 'cy')]
        },
    }

    se_report = {}
    for k, vals in se_gates.items():
        g = torch.cat(vals, dim=0)
        se_report[k] = {
            'sat_pct': float(((g < 0.01) | (g > 0.99)).float().mean().item() * 100.0),
            'lt001_pct': float((g < 0.01).float().mean().item() * 100.0),
            'gt099_pct': float((g > 0.99).float().mean().item() * 100.0),
            'mean': float(g.mean().item()),
            'std': float(g.std().item()),
        }

    bn2d_report = {}
    for lname, mod in target_layers.items():
        bn2d_report[lname] = {}
        for b in ('front', 'other'):
            sub = getattr(mod, b)
            rm2 = sub.running_mean.detach().cpu().double()
            rv2 = sub.running_var.detach().cpu().double()
            rs2 = torch.sqrt(rv2 + sub.eps)
            a = bn2d_acc[lname][b]
            m_val = a['sum'] / a['n']
            v_val = (a['sq'] / a['n'] - m_val * m_val).clamp_min(0.0)
            dmu = (m_val - rm2).abs() / rs2
            vr = (v_val + sub.eps) / (rv2 + sub.eps)
            bn2d_report[lname][b] = {
                'num_batches_tracked': int(sub.num_batches_tracked.item()),
                'dmu_mean_sigma': float(dmu.mean().item()),
                'dmu_max_sigma': float(dmu.max().item()),
                'var_ratio_median': float(vr.median().item()),
                'var_ratio_mean': float(vr.mean().item()),
                'var_ratio_p95': float(torch.quantile(vr, 0.95).item()),
            }

    return {'bn1d': bn1d_report, 'se': se_report, 'bn2d': bn2d_report}


def main():
    cfg = config('frozen')
    assert cfg['seed'] == 0 and cfg['epochs'] == 12 and not cfg['amp']
    assert cfg['per_device_batch_size'] == 8 and cfg['global_batch_size'] == 32
    assert cfg['backbone_mode'] == 'frozen' and cfg['backbone_lr'] == 0.0

    device, proof = setup()
    rank = device.index
    dist.init_process_group(backend='nccl', timeout=timedelta(hours=1))
    assert dist.get_backend() == 'nccl' and dist.get_world_size() == 4 and dist.get_rank() == rank
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic

    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        stream = (OUT / 'iterations.jsonl').open('w', buffering=1)
    dist.barrier()

    monitor = TrainingMonitor(OUT, device, rank, 4)
    data = V4ADataset(cfg, 'train')
    assert len(data) == 85109
    indices = epoch_indices(len(data), 0, rank)
    per_epoch = len(indices) // 8
    assert per_epoch == 2660
    loader = DataLoader(
        data, sampler=indices[: STEPS * 8], batch_size=8,
        num_workers=cfg['workers'], pin_memory=True,
        prefetch_factor=cfg['prefetch_factor'], persistent_workers=True,
    )

    torch.manual_seed(0)
    model = build(cfg).to(device)
    frozen_trainable = sum(p.numel() for p in model.img_backbone.parameters() if p.requires_grad)
    assert frozen_trainable == 0
    frozen_snap = {n: p.detach().clone() for n, p in model.img_backbone.named_parameters()}

    net = DistributedDataParallel(model, device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer(model, cfg)
    trainable = [p for g in opt.param_groups for p in g['params']]
    assert set(trainable) == {p for p in model.parameters() if p.requires_grad}
    groups = grad_groups(model)

    net.train()
    assert not model.img_backbone.training
    torch.manual_seed(rank)
    dist.barrier()
    torch.cuda.synchronize()

    rows = []
    diag_batches = []
    start = tic = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        x, y = move(batch, device)
        if step > STEPS - 4:  # keep last 4 batches (32 frames/rank) for eval BN/SE + 1 batch/rank (32 total) for blind
            diag_batches.append({k: v.detach().clone() for k, v in x.items()})
        pred, raw, weighted = training_forward(net, model, x, y, cfg)
        total = sum(weighted.values())
        stats = torch.stack([total.detach(), *[raw[k].detach() for k in KEYS]])
        dist.all_reduce(stats)
        stats /= 4
        monitor.check_finite(stats, step, 1)
        total.backward()
        if any((p.grad is not None) != p.requires_grad for p in model.parameters()):
            raise RuntimeError('Gradient routing invariant broken')
        if any(p.grad is not None for p in model.img_backbone.parameters()):
            raise RuntimeError('Frozen backbone received gradient')

        torch.cuda.synchronize()
        begin = time.perf_counter()
        g_vals = torch.stack([norm(g) for g in groups.values()])
        monitor.check_finite(g_vals, step, 1, phase='module_grad')
        g_dict = dict(zip(groups, g_vals.tolist()))
        torch.cuda.synchronize()
        extra = time.perf_counter() - begin

        grad = torch.nn.utils.clip_grad_norm_(trainable, cfg['grad_clip'])
        monitor.check_finite(grad, step, 1, phase='gradient')
        factor = rate(step - 1, per_epoch * cfg['epochs'], cfg)
        opt.param_groups[0]['lr'] = cfg['lr'] * factor
        opt.step()
        opt.zero_grad(set_to_none=True)
        update_ema(ema, model, cfg['ema_decay'])
        if step in (1, 100):
            verify_device_nodes()

        torch.cuda.synchronize()
        dt = time.perf_counter() - tic
        timing = torch.tensor(
            [dt, dt - extra, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
            device=device,
        )
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        if rank == 0:
            row = dict(
                update=step, finite=True, total=stats[0].item(),
                losses=dict(zip(KEYS, stats[1:].tolist())),
                grads=g_dict, grad_preclip=grad.item(), lr=cfg['lr'] * factor,
                step_seconds=timing[0].item(), production_seconds=timing[1].item(),
                peak_allocated_gib=timing[2].item(), peak_reserved_gib=timing[3].item(),
            )
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            rows.append(row)
            if step == 1 or step % 20 == 0:
                print(json.dumps(row), flush=True)
        del batch, pred, y, raw, weighted, total, x
        tic = time.perf_counter()

    # Verify frozen backbone weights strictly unchanged
    max_frozen_delta = max((p.detach() - frozen_snap[n]).abs().max().item()
                           for n, p in model.img_backbone.named_parameters())
    assert max_frozen_delta == 0.0

    # Sync BN buffers from rank 0 for eval diagnostics (matching validation protocol)
    for buf in model.buffers():
        dist.broadcast(buf, 0)

    # 32-frame blind-drive test (8 frames per rank x 4 ranks = 32 frames)
    blind_res = blind(model, diag_batches[-1])
    bn_se_res = inspect_bn_se(model, diag_batches, device) if rank == 0 else None

    proof.update(
        backend='nccl',
        per_rank_batch_size=8,
        global_batch_size=32,
        frozen_trainable_params=frozen_trainable,
        max_frozen_delta=max_frozen_delta,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        elapsed_seconds=time.perf_counter() - start,
        blind=blind_res,
        nodes=verify_device_nodes(),
    )
    save(OUT / f'rank_{rank}.json', proof)
    dist.barrier()

    if rank == 0:
        stream.close()
        ranks = [read(OUT / f'rank_{i}.json') for i in range(4)]
        losses_trend = {k: trend(np.array([r['losses'][k] for r in rows])) for k in KEYS}
        total_trend = trend(np.array([r['total'] for r in rows]))
        grad_summary = {}
        for k in groups:
            vals = np.array([r['grads'][k] for r in rows])
            grad_summary[k] = dict(
                first20=float(vals[:20].mean()),
                last20=float(vals[-20:].mean()),
                median=float(np.median(vals)),
                max=float(vals.max()),
            )
        timing_arr = np.array([r['production_seconds'] for r in rows[10:]])
        blind_all_max = max(r['blind']['all']['max_l2_m'] for r in ranks)
        blind_front_max = max(r['blind']['front']['max_l2_m'] for r in ranks)
        blind_all_changed = sum(r['blind']['all']['changed'] for r in ranks)
        blind_front_changed = sum(r['blind']['front']['changed'] for r in ranks)

        checks = {
            'finite': all(r['finite'] for r in rows),
            'total_descending': total_trend['last20'] < total_trend['first20'],
            'depth_descending': losses_trend['depth']['last20'] < losses_trend['depth']['first20'],
            'depth_se_sat_lt_5pct': bn_se_res['se']['depth_se']['sat_pct'] < 5.0,
            'context_se_sat_lt_5pct': bn_se_res['se']['context_se']['sat_pct'] < 5.0,
            'bn1d_no_explosion': bn_se_res['bn1d']['front_max_abs_z'] < 5.0 and bn_se_res['bn1d']['other_max_abs_z'] < 5.0,
            'frozen_zero': all(r['frozen_trainable_params'] == 0 and r['max_frozen_delta'] == 0.0 for r in ranks),
            'blind_all_ge_5m': blind_all_max >= 5.0,
            'blind_front_ge_1m': blind_front_max >= 1.0,
        }
        summary = dict(
            passed=all(checks.values()),
            checks=checks,
            updates=STEPS,
            per_rank_batch_size=8,
            global_batch_size=32,
            total=total_trend,
            losses=losses_trend,
            grads=grad_summary,
            bn_se=bn_se_res,
            blind={
                'all_max_l2_m': blind_all_max,
                'all_changed': blind_all_changed,
                'front_max_l2_m': blind_front_max,
                'front_changed': blind_front_changed,
                'frames': 32,
            },
            peak_allocated_gib=max(r['allocated_gib'] for r in ranks),
            peak_reserved_gib=max(r['reserved_gib'] for r in ranks),
            mean_step_seconds=float(timing_arr.mean()),
            median_step_seconds=float(np.median(timing_arr)),
            est_epoch_train_minutes=float(timing_arr.mean() * 2660 / 60.0),
        )
        save(OUT / 'summary.json', summary)
        print('=== GATE_SUMMARY ===', flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    monitor.close()
    dist.barrier()
    dist.destroy_process_group()
