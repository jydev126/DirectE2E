"""Exactly 100 navtrain updates. No continuation, evaluation set or checkpoint writer."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('a', 'gate')
    raise SystemExit(0)

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.v3_data import read, save, sha
from env.e2e.v4_gate import KEYS, trend
from env.e2e.v4_runtime import setup, move, training_forward
from env.e2e.v4_train import epoch_indices, rate
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_runtime import WORK, V4, build, config, optimizer, sources
from env.navsim.device_guard import verify_device_nodes
from env.navsim.train import update_ema
from env.navsim.training_monitor import TrainingMonitor

OUT = WORK/'gate'
STEPS = 100


def groups(model):
    return {
        'backbone': list(model.img_backbone.parameters()),
        'lifting': [*model.depth_net.parameters(), *model.backward_projection.parameters()],
        'planner': [p for n, p in model.planner_head.named_parameters() if not n.startswith('scorer.')],
        'scorer': list(model.planner_head.scorer.parameters()),
    }


def norm(params):
    return torch.stack([p.grad.detach().norm() for p in params if p.requires_grad]).norm()


@torch.no_grad()
def blind(model, x):
    """Compare one post-update eval batch with identical non-visual inputs and all four sweeps."""
    model.eval()
    ref = model(x, return_details=True)
    result = {}
    for name, keys in [('front', ('front',)), ('all', ('front', 'images'))]:
        masked = dict(x)
        for k in keys:
            masked[k] = torch.zeros_like(x[k])
        out = model(masked, return_details=True)
        delta = out['poses'][..., :2]-ref['poses'][..., :2]
        result[name] = dict(max_l2_m=delta.norm(dim=-1).max().item(), max_axis_m=delta.abs().max().item(),
                            changed=int((out['selected'] != ref['selected']).sum()),
                            score_max=(out['score']-ref['score']).abs().max().item())
    return result


def summarize(rows, devices, out=OUT):
    if [r['update'] for r in rows] != list(range(1, STEPS+1)):
        raise ValueError('Incomplete gate')
    indices = [i for d in devices for i in d['indices']]
    losses = {k: trend(np.array([r['losses'][k] for r in rows])) for k in KEYS}
    total = trend(np.array([r['total'] for r in rows]))
    grads = {}
    for k in rows[0]['grads']:
        values = np.array([r['grads'][k] for r in rows])
        grads[k] = dict(min=float(values.min()), median=float(np.median(values)), max=float(values.max()),
                        first20=float(values[:20].mean()), last20=float(values[-20:].mean()))
    baseline = read(V4/'summary.json')
    timing = np.array([r['production_seconds'] for r in rows[10:]])
    checks = dict(physical=[d['physical'] for d in devices] == [4, 5, 6, 7] and all(d['physical_guard'] for d in devices),
                  train_order=len(set(indices)) == len(indices) == 3200 and all(
                      d['indices'] == epoch_indices(85109, 0, i)[:800] for i, d in enumerate(devices)),
                  finite=all(r['finite'] for r in rows), nonzero=all(g['min'] > 0 for g in grads.values()),
                  blind=all(d['blind']['all']['max_l2_m'] > 0 for d in devices),
                  descending=total['last20'] < total['first20'] and not total['sustained_divergence'])
    return dict(passed=all(checks.values()), checks=checks, updates=len(rows), unique_frames=len(set(indices)),
                trends=losses, total=total, gradients=grads, per_rank=devices,
                peak_allocated_gib=max(d['allocated_gib'] for d in devices),
                peak_reserved_gib=max(d['reserved_gib'] for d in devices),
                mean_seconds=float(timing.mean()), median_seconds=float(np.median(timing)),
                actual_mean_seconds=float(np.mean([r['step_seconds'] for r in rows])),
                epoch_minutes=float(timing.mean()*2660/60), v4_seconds=baseline['mean_seconds'],
                v4_epoch_minutes=baseline['mean_seconds']*2660/60,
                log_sha256=sha(out/'iterations.jsonl'))


def main():
    cfg = config('trainable')
    units = read(WORK/'units.json')
    if not units['passed'] or units['sources'] != sources():
        raise RuntimeError('Missing or stale V4-A tests')
    device, proof = setup()
    # The concurrent V5-C job owns the PPU collective path. Gloo runs the
    # same four-rank DDP reductions without competing NCCL device kernels.
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    assert dist.get_world_size() == 4 and device.index == rank
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic
    OUT.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        stream = (OUT/'iterations.jsonl').open('x', buffering=1)
        save(OUT/'release.json', dict(config=cfg, sources=units['sources'], units=sha(WORK/'units.json'),
                                      gate=sha(__file__), launcher=sha('env/e2e/v4a_run.sh')))
    monitor = TrainingMonitor(OUT, device, rank, 4)
    data = V4ADataset(cfg, 'train')
    assert len(data) == 85109
    indices = epoch_indices(len(data), 0, rank)
    per_epoch = len(indices)//cfg['per_device_batch_size']
    assert per_epoch == 2660 and cfg['global_batch_size'] == 32
    loader = DataLoader(data, sampler=indices[:800], batch_size=8, num_workers=cfg['workers'],
                        prefetch_factor=cfg['prefetch_factor'], pin_memory=True, persistent_workers=True)
    model = build(cfg).to(device)
    assert model.img_backbone.audit in [{k: v for k, v in d.items() if k != 'shapes'} for d in units['weights']]
    net = DistributedDataParallel(model, device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer(model, cfg)
    params = groups(model)
    observed = []
    proof.update(tf32=True, deterministic=True, backend=dist.get_backend(),
                 initial_free_gib=torch.cuda.mem_get_info()[0]/2**30)
    save(OUT/f'rank_{rank}.json', proof)
    net.train()
    rows = []
    torch.manual_seed(rank)
    dist.barrier()
    torch.cuda.synchronize()
    start = tic = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        observed.extend(batch[1]['index'].tolist())
        x, y = move(batch, device)
        pred, raw, weighted = training_forward(net, model, x, y, cfg)
        total = sum(weighted.values())
        stats = torch.stack([total.detach(), *[raw[k].detach() for k in KEYS]])
        dist.all_reduce(stats)
        stats /= 4
        monitor.check_finite(stats, step, 1)
        total.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        if missing:
            raise RuntimeError(f'Disconnected parameters: {missing}')
        torch.cuda.synchronize()
        probe = time.perf_counter()
        values = torch.stack([norm(group) for group in params.values()])
        monitor.check_finite(values, step, 1, phase='module_grad')
        if not (values > 0).all():
            raise FloatingPointError(f'Zero component gradient at {step}: {values.tolist()}')
        if step in (1, STEPS):
            proof[f'grads_{step}'] = dict(zip(params, values.tolist()))
        torch.cuda.synchronize()
        extra = time.perf_counter()-probe
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        monitor.check_finite(grad, step, 1, phase='gradient')
        factor = rate(step-1, per_epoch*cfg['epochs'], cfg)
        for group, name in zip(opt.param_groups, ('lr', 'backbone_lr')):
            group['lr'] = cfg[name]*factor
        opt.step()
        opt.zero_grad(set_to_none=True)
        update_ema(ema, model, cfg['ema_decay'])
        verify_device_nodes()
        torch.cuda.synchronize()
        duration = time.perf_counter()-tic
        timing = torch.tensor([duration, duration-extra, torch.cuda.max_memory_allocated()/2**30], device=device)
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        if rank == 0:
            dt, prod, peak = timing.tolist()
            row = dict(update=step, timestamp=time.time(), total=stats[0].item(), finite=True,
                       losses=dict(zip(KEYS, stats[1:].tolist())), grads=dict(zip(params, values.tolist())),
                       grad_preclip=grad.item(), lr=opt.param_groups[0]['lr'], backbone_lr=opt.param_groups[1]['lr'],
                       step_seconds=dt, production_seconds=prod, peak_allocated_gib=peak)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            rows.append(row)
            for key, val in dict(**row['losses'], total=row['total'], lr=row['lr'], grad=row['grad_preclip']).items():
                monitor.writer.add_scalar('train/'+key, val, step)
            for key, val in row['grads'].items():
                monitor.writer.add_scalar('grad/'+key, val, step)
            if step == 1 or step % 10 == 0:
                print(json.dumps(row), flush=True)
                monitor.writer.flush()
        del batch, y, pred, total, raw, weighted
        tic = time.perf_counter()
    assert step == STEPS and observed == indices[:800]
    proof.update(indices=observed, seconds=time.perf_counter()-start,
                 allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    proof.update(blind=blind(model, x), nodes=verify_device_nodes())
    save(OUT/f'rank_{rank}.json', proof)
    monitor.close()
    dist.barrier()
    if rank == 0:
        stream.close()
        report = summarize(rows, [read(OUT/f'rank_{i}.json') for i in range(4)])
        save(OUT/'summary.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'per_rank'}), flush=True)
    dist.destroy_process_group()
    if rank == 0 and not report['passed']:
        raise RuntimeError('Gate checks failed. Stopped without training continuation.')
