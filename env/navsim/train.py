"""Train a NAVSIM planner with an explicit four-frame history and epoch-boundary resume."""
import argparse
import contextlib
import copy
import fcntl
import json
import math
import os
import random
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from env.runtime import ROOT, digest
from env.navsim.data import NavtrainDataset, split_config
from env.navsim.visual_config import visual_identity, validate_visual_checkpoint
from mmdet3d.models.navsim_planner import NavsimPlanner, trajectory_loss


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, value in zip(ema.parameters(), model.parameters()):
        average.lerp_(value.detach(), 1 - decay)
    # Preserve the batch norm statistics from the actual forward passes.
    for average, value in zip(ema.buffers(), model.buffers()):
        average.copy_(value)


def move(batch, device):
    x, target = batch
    return {k: v.to(device, non_blocking=True) for k, v in x.items()}, target.to(device, non_blocking=True)


def log(out, **row):
    row['timestamp_unix'] = time.time()
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with (out / 'metrics.jsonl').open('a') as stream:
        stream.write(line + '\n')


def main():
    route = argparse.ArgumentParser(add_help=False)
    route.add_argument('--config', type=Path)
    selected, _ = route.parse_known_args()
    if selected.config and json.loads(selected.config.read_text()).get('arch_version') == 'v2a':
        from env.navsim.train_v2a import main as train_v2a
        return train_v2a()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--visual-ema', type=Path)
    group.add_argument('--resume', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Two tiny epochs on real train/val samples')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--benchmark-updates', type=int, default=0,
                        help='Full-config optimizer updates, then timed validation batches; no training checkpoint')
    parser.add_argument('--stop-after-updates', type=int, default=0,
                        help='Fresh short run: validate and save after this many optimizer updates; no mid-epoch resume')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    resume_checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    # New v1 weights have an explicit architecture tag; retain legacy identities
    # when resuming an existing v1 run that predates this field.
    if resume_checkpoint is None or 'arch_version' in resume_checkpoint['config']:
        cfg.setdefault('arch_version', 'v1')
    if args.benchmark_updates < 0 or (args.benchmark_updates and (args.smoke or args.resume)):
        parser.error('Benchmark requires a fresh full-config run')
    if args.stop_after_updates < 0 or (args.stop_after_updates and (args.smoke or args.resume or args.benchmark_updates or args.stop_after_epoch)):
        parser.error('Update-limited short training requires a fresh full-config run')
    torch.backends.cuda.matmul.allow_tf32 = cfg.get('tf32_matmul', False)
    torch.backends.cudnn.allow_tf32 = cfg.get('tf32_cudnn', True)
    world = int(os.getenv('WORLD_SIZE', 1))
    rank = int(os.getenv('RANK', 0))
    local_rank = int(os.getenv('LOCAL_RANK', 0))
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not args.smoke and rank == 0:
        spec, _ = split_config()
        with contextlib.closing(sqlite3.connect(args.index.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            indexed = {row[0] for row in db.execute('SELECT token FROM scenes')}
        if indexed != set(spec['tokens']):
            raise ValueError('Training index must cover the complete official navtrain token manifest')
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        run_lock = (args.out / 'run.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = sorted(args.out.glob('epoch_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
        if saved and (not args.resume or args.resume.resolve() != saved[-1].resolve()):
            raise ValueError('Choose a new output directory or resume its latest complete epoch')
        if (args.out / 'metrics.jsonl').exists() and not args.resume:
            raise FileExistsError(f'{args.out} already contains a run')
    train, val = [NavtrainDataset(args.index, os.environ['OPENSCENE_DATA_ROOT'], s) for s in ('train', 'val')]
    batch = cfg['per_device_batch_size']
    global_batch = cfg['global_batch_size']
    if args.smoke and world == 1:
        global_batch = 2 * batch
    if global_batch % (batch * world):
        raise ValueError('global_batch_size must be divisible by per_device_batch_size * world_size')
    accumulation = global_batch // (batch * world)
    epochs = 2 if args.smoke else cfg['epochs']
    if args.smoke:
        train = Subset(train, range(min(len(train), 2 * global_batch)))
        val = Subset(val, range(min(len(val), global_batch)))
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=seed)
    workers = min(1, cfg['workers']) if args.smoke else cfg['workers']
    load = dict(batch_size=batch, num_workers=workers, pin_memory=True,
                persistent_workers=workers > 0)
    if workers:
        load['prefetch_factor'] = cfg.get('prefetch_factor', 1)
    train_loader = DataLoader(train, sampler=sampler, **load)
    val_loader = DataLoader(val, sampler=range(rank, len(val), world), **load)
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    if args.stop_after_updates > updates_per_epoch:
        parser.error('Short training cannot exceed one epoch')
    plan_steps = updates_per_epoch * epochs
    resolved_visual, visual_sha256 = visual_identity(cfg['visual_config'], cfg.get('arch_version'))
    identity = dict(config=cfg, index_sha256=digest(args.index), smoke=args.smoke, world_size=world,
                    visual_config_sha256=visual_sha256)
    model = NavsimPlanner(cfg['visual_config'])
    checkpoint, resume_checkpoint = resume_checkpoint, None
    if args.resume:
        validate_visual_checkpoint(checkpoint)
        if checkpoint.get('partial_epoch', False):
            raise ValueError('Update-limited checkpoint is for evaluation, not epoch-boundary resume')
        if checkpoint['identity'] != identity:
            raise ValueError('Resume config, split, world size or smoke mode differs from checkpoint')
        model.load_state_dict(checkpoint['model'])
        initialization = checkpoint['initialization']
    else:
        initialization = model.load_visual_ema(args.visual_ema)
        initialization.update(path=str(args.visual_ema), sha256=digest(args.visual_ema))
    model = model.to(device)
    net = DistributedDataParallel(model, device_ids=[local_rank]) if world > 1 else model
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for name, p in model.named_parameters() if not name.startswith('img_backbone.') and p.requires_grad]
    backbone = [p for p in model.img_backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([dict(params=params), dict(params=backbone, lr=cfg['backbone_lr'])],
                                  lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start_epoch = step = 0
    if checkpoint is not None:
        ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch, step = checkpoint['epoch'], checkpoint['step']
        del checkpoint
    if rank == 0:
        sources = ('env/navsim/train.py', 'env/navsim/data.py', 'env/navsim/visual_config.py',
                   'mmdet3d/models/navsim_planner.py')
        implementation = {f: digest(ROOT / f) for f in sources}
        log(args.out, torch_version=str(torch.__version__), source_sha256=implementation,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
            event='resume' if args.resume else 'start', initialization=initialization,
            train=len(train), val=len(val), epochs=epochs, effective_batch=global_batch,
            benchmark_updates=args.benchmark_updates, stop_after_updates=args.stop_after_updates,
            updates_per_epoch=updates_per_epoch,
            microbatches_per_update=accumulation, **identity)
    timings = []
    warmup = min(cfg['warmup_steps'], max(plan_steps-1, 0))
    for epoch in range(start_epoch, epochs):
        net.train()
        sampler.set_epoch(epoch)
        torch.manual_seed(seed + epoch * world + rank)
        total = torch.zeros(2, device=device)
        group_samples = 0
        loss_window = torch.zeros_like(total)
        partial_epoch = False
        torch.cuda.synchronize()
        update_start = data_start = time.perf_counter()
        data_time = 0.
        for i, item in enumerate(train_loader):
            data_time += time.perf_counter() - data_start
            x, y = move(item, device)
            sync = (i + 1) % accumulation == 0 or i + 1 == len(train_loader)
            with net.no_sync() if world > 1 and not sync else contextlib.nullcontext():
                loss = trajectory_loss(net(x), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite train loss')
                (loss * y.size(0)).backward()
            group_samples += y.size(0)
            total[0] += loss.detach() * y.size(0)
            total[1] += y.size(0)
            if args.stop_after_updates:
                loss_window[0] += loss.detach() * y.size(0)
                loss_window[1] += y.size(0)
            if not sync:
                data_start = time.perf_counter()
                continue
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(group_samples)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
            if step < warmup:
                ratio = (step + 1) / warmup
            else:
                fraction = (step - warmup) / max(1, plan_steps - warmup - 1)
                floor = cfg['minimum_lr_ratio']
                ratio = floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2
            for group, lr in zip(optimizer.param_groups, (cfg['lr'], cfg['backbone_lr'])):
                group['lr'] = ratio * lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_ema(ema, model, cfg['ema_decay'])
            group_samples = 0
            step += 1
            torch.cuda.synchronize()
            step_finished = time.perf_counter()
            elapsed = step_finished - update_start
            timing = torch.tensor([data_time, elapsed], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            timing = timing.cpu().tolist()
            timings.append(timing)
            short_log = args.stop_after_updates and (step % 100 == 0 or step == args.stop_after_updates)
            window_loss = {}
            if short_log:
                if world > 1:
                    dist.all_reduce(loss_window)
                window_loss = dict(train_loss_window=float(loss_window[0]/loss_window[1]),
                                   train_samples_window=int(loss_window[1]))
                loss_window.zero_()
            if rank == 0 and (args.benchmark_updates or step <= 2 or (short_log if args.stop_after_updates else step % 50 == 0)):
                log(args.out, event='update', epoch=epoch+1, step=step, last_rank0_loss=float(loss.detach()),
                    grad_norm=float(norm), lr=optimizer.param_groups[0]['lr'],
                    data_time=timing[0], iter_time=timing[1], samples_per_sec=global_batch/timing[1],
                    **window_loss)
            # Include timing reduction/logging overhead in the next wall-clock update.
            update_start, data_start = step_finished, time.perf_counter()
            data_time = 0.
            if args.stop_after_updates and step >= args.stop_after_updates:
                partial_epoch = i+1 != len(train_loader)
                break
            if args.benchmark_updates and step >= args.benchmark_updates:
                break
        if world > 1:
            dist.all_reduce(total)
            for buffer in ema.buffers():
                dist.broadcast(buffer, 0)
        scores = torch.zeros(4, device=device, dtype=torch.float64)
        torch.cuda.synchronize()
        val_start = time.perf_counter()
        with torch.no_grad():
            for val_i, item in enumerate(val_loader):
                x, y = move(item, device)
                pred = ema(x)
                error = (pred[..., :2] - y[..., :2]).norm(dim=-1)
                scores[0] += trajectory_loss(pred, y) * y.size(0)
                scores[1] += error.mean(1).sum()
                scores[2] += error[:, -1].sum()
                scores[3] += y.size(0)
                if args.benchmark_updates and val_i >= 19:
                    break
        torch.cuda.synchronize()
        val_seconds = time.perf_counter() - val_start
        if world > 1:
            dist.all_reduce(scores)
            val_duration = torch.tensor(val_seconds, device=device, dtype=torch.float64)
            dist.all_reduce(val_duration, op=dist.ReduceOp.MAX)
            val_seconds = float(val_duration)
        if args.benchmark_updates:
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Nonfinite benchmark validation')
            if rank == 0:
                steady = np.asarray(timings[min(10, len(timings)-1):])
                train_seconds = float(steady[:, 1].mean() * plan_steps)
                val_estimate = val_seconds / int(scores[-1]) * len(val) * epochs
                summary = dict(updates=step, global_batch=global_batch, train_samples=len(train),
                               planned_updates=plan_steps, warmup_updates_excluded=min(10, len(timings)-1),
                               data_time=float(steady[:, 0].mean()), iter_time=float(steady[:, 1].mean()),
                               samples_per_sec=float(global_batch/steady[:, 1].mean()),
                               train_seconds_estimate=train_seconds, validation_seconds_estimate=val_estimate,
                               total_seconds_estimate=train_seconds+val_estimate,
                               validation_measured_samples=int(scores[-1]), validation_seconds=val_seconds,
                               timing_scope='max across ranks per optimizer update; includes four microbatches; '
                                            'data_time is host DataLoader wait (may overlap preceding backward); '
                                            'ETA excludes checkpoint IO and extrapolates 20 validation batches',
                               identity=identity)
                (args.out / 'benchmark.json').write_text(json.dumps(summary, indent=2) + '\n')
                log(args.out, event='benchmark_complete', **summary)
            break
        if int(scores[-1]) != len(val) or not torch.isfinite(scores).all():
            raise RuntimeError('Validation coverage or numerical check failed')
        if rank == 0:
            path = args.out / (f'step_{step}.pth' if partial_epoch else f'epoch_{epoch+1}.pth')
            tmp = path.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                            epoch=epoch if partial_epoch else epoch+1, step=step,
                            partial_epoch=partial_epoch, identity=identity, config=cfg,
                            resolved_visual_config=resolved_visual, visual_config_sha256=visual_sha256,
                            initialization=initialization), tmp)
            os.replace(tmp, path)
            log(args.out, event='short_complete' if partial_epoch else 'epoch', epoch=epoch+1,
                partial_epoch=partial_epoch, step=step, checkpoint=path.name,
                train_loss=float(total[0]/total[1]), val_samples=int(scores[-1]),
                val_ema_loss=float(scores[0]/scores[-1]), val_ema_ade_m=float(scores[1]/scores[-1]),
                val_ema_fde_m=float(scores[2]/scores[-1]))
        if world > 1:
            dist.barrier()
        if epoch+1 == args.stop_after_epoch or (args.stop_after_updates and step >= args.stop_after_updates):
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
