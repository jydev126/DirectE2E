"""100-step 8x RTX 5090 NCCL gate for V4-L: stability, loss trend, memory, throughput, blind-drive."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('l', 'gate')
    raise SystemExit(0)

import json
import os
import time
from datetime import timedelta
from pathlib import Path

from env.e2e.v4l_runtime import build_model, build_optimizer, load_config, training_forward_v4l
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from env.e2e.v3_data import save
from env.e2e.v4b_runtime import move, setup_5090
from env.e2e.v4b_train import epoch_indices, lr_factor
from env.e2e.v4l_data import V4LDataset


def _group_grad_norm(model, prefix_list):
    grads = [p.grad.detach() for n, p in model.named_parameters()
             if p.grad is not None and n.startswith(tuple(prefix_list))]
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).item()


@torch.no_grad()
def blind_drive_check(model, batch, device, amp_bf16=True):
    """Compare selected trajectory against front-blackout and all-camera-blackout."""
    model.eval()
    raw = model.module if hasattr(model, 'module') else model
    batch, = move([batch], device)

    def _infer(x):
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_bf16):
            bev = raw.encode_bev(x, return_depth=False)
        with torch.amp.autocast(device_type='cuda', enabled=False):
            return raw.planner_head(bev.float(), x['ego_status'].float(), x['command'].float())

    base = _infer(batch)

    front_zero = dict(batch, front=torch.zeros_like(batch['front']))
    out_f = _infer(front_zero)

    all_zero = dict(batch, front=torch.zeros_like(batch['front']), images=torch.zeros_like(batch['images']))
    out_a = _infer(all_zero)

    def _stats(ref, alt):
        disp = (ref['poses'][..., :2] - alt['poses'][..., :2]).norm(dim=-1)
        changed = int((ref['selected'] != alt['selected']).sum().item())
        return float(disp.max().item()), changed, len(ref['selected'])

    f_max, f_chg, n = _stats(base, out_f)
    a_max, a_chg, _ = _stats(base, out_a)
    return dict(
        n=n,
        front_blackout_max_disp_m=f_max,
        front_blackout_changed=f_chg,
        all_blackout_max_disp_m=a_max,
        all_blackout_changed=a_chg,
    )


def main():
    cfg = load_config()
    out_dir = Path(cfg['work_dir']) / 'gate_100'
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world_size > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))

    setup_5090(cfg['deterministic'], cfg['tf32_matmul'], cfg['seed'] + rank)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    per_bs = int(cfg['per_device_batch_size'])
    global_bs = int(cfg['global_batch_size'])
    assert per_bs * world_size == global_bs, f'{per_bs}*{world_size} != {global_bs}'

    dataset = V4LDataset(cfg, 'train')
    rank_indices = epoch_indices(len(dataset), 1, rank, world_size, per_bs)[:100 * per_bs]
    loader = DataLoader(
        Subset(dataset, rank_indices),
        batch_size=per_bs,
        shuffle=False,
        num_workers=int(cfg['workers']),
        prefetch_factor=int(cfg['prefetch_factor']),
        pin_memory=True,
        drop_last=True,
    )

    model = build_model(cfg, load_pretrained=True).to(device)
    ddp_model = (
        DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False, static_graph=True)
        if world_size > 1 else model
    )
    opt = build_optimizer(model, cfg)
    total_steps = ((len(dataset) + global_bs - 1) // global_bs) * int(cfg['epochs'])

    torch.cuda.reset_peak_memory_stats(device)
    records = []
    last_batch = None
    ddp_model.train()

    t0 = time.perf_counter()
    for step, (batch, labels) in enumerate(loader, 1):
        lr_scale = lr_factor(step - 1, total_steps, cfg)
        opt.param_groups[0]['lr'] = float(cfg['backbone_lr']) * lr_scale
        opt.param_groups[-1]['lr'] = float(cfg['lr']) * lr_scale

        last_batch = batch
        batch_dev, labels_dev = move([batch, labels], device)
        opt.zero_grad(set_to_none=True)

        total, losses, _ = training_forward_v4l(
            ddp_model, batch_dev, labels_dev, cfg['loss_weights'], amp_bf16=cfg.get('amp_bf16', True),
        )
        assert torch.isfinite(total), f'Non-finite loss at step {step}: {total}'
        total.backward()

        g_backbone = _group_grad_norm(model, ['img_backbone.'])
        g_lifting = _group_grad_norm(model, ['img_neck.', 'depth_net.', 'backward_projection.', 'temporal.', 'img_bev_encoder_'])
        g_planner = _group_grad_norm(model, ['planner_head.'])
        g_total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip']), error_if_nonfinite=True).item())
        assert np.isfinite(g_total), f'Non-finite grad_norm at step {step}'
        opt.step()

        values = torch.stack([total.detach(), *(v.detach() for v in losses.values())])
        dist.all_reduce(values, op=dist.ReduceOp.AVG)
        assert torch.isfinite(values).all() and values[-1] > 0
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec = dict(
            step=step,
            total=values[0].item(),
            **dict(zip(losses, values[1:].tolist())),
            g_backbone=g_backbone,
            g_lifting=g_lifting,
            g_planner=g_planner,
            g_total=g_total,
            dt=dt,
        )
        records.append(rec)
        if rank == 0 and (step % 20 == 0 or step == 1):
            print(
                f'[V4-L gate {step}/100] loss={rec["total"]:.4f} depth={rec["depth"]:.4f} '
                f'gnorm={g_total:.2f} dt={dt:.2f}s',
                flush=True,
            )

    assert len(records) == 100
    for buf in model.buffers():
        dist.broadcast(buf, 0)
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_resv_gib = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    blind = blind_drive_check(model, last_batch, device, amp_bf16=cfg.get('amp_bf16', True))

    rank_payload = dict(
        rank=rank,
        peak_alloc_gib=peak_alloc_gib,
        peak_resv_gib=peak_resv_gib,
        blind=blind,
    )
    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_payload)
    else:
        gathered = [rank_payload]

    if rank == 0:
        first20_total = float(np.mean([r['total'] for r in records[:20]]))
        last20_total = float(np.mean([r['total'] for r in records[-20:]]))
        first20_depth = float(np.mean([r['depth'] for r in records[:20]]))
        last20_depth = float(np.mean([r['depth'] for r in records[-20:]]))
        steady_dt = [r['dt'] for r in records[10:]]
        front_max = max(g['blind']['front_blackout_max_disp_m'] for g in gathered)
        all_max = max(g['blind']['all_blackout_max_disp_m'] for g in gathered)
        front_chg = sum(g['blind']['front_blackout_changed'] for g in gathered)
        all_chg = sum(g['blind']['all_blackout_changed'] for g in gathered)
        total_n = sum(g['blind']['n'] for g in gathered)

        passed = (
            len(records) == 100 and total_n == 32
            and max(g['peak_alloc_gib'] for g in gathered) < 30
            and last20_total < first20_total
            and last20_depth < first20_depth
            and front_max >= 1.0
            and all_max >= 5.0
        )
        summary = dict(
            updates=len(records),
            passed=passed,
            total_first20=first20_total,
            total_last20=last20_total,
            depth_first20=first20_depth,
            depth_last20=last20_depth,
            mean_s_per_iter=float(np.mean(steady_dt)),
            median_s_per_iter=float(np.median(steady_dt)),
            max_peak_alloc_gib=max(g['peak_alloc_gib'] for g in gathered),
            max_peak_resv_gib=max(g['peak_resv_gib'] for g in gathered),
            blind_drive=dict(
                n=total_n,
                front_max_disp_m=front_max,
                front_changed=front_chg,
                all_max_disp_m=all_max,
                all_changed=all_chg,
            ),
            ranks=gathered,
        )
        save(out_dir / 'summary.json', summary)
        with (out_dir / 'iterations.jsonl').open('w') as f:
            for r in records:
                f.write(json.dumps(r) + '\n')
        print(f'[V4-L gate] passed={passed} summary -> {out_dir / "summary.json"}', flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
