"""Guarded scorer-only DDP. Stage 2 ends at exactly 100 updates; Stage 3 is gated."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from env.e2e.listwise_cache import atomic_json, digest, read
from env.e2e.listwise_runtime import (CanonicalDataset, learning_rate, load_config, load_generator,
                                    setup_device, to_device)
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.navsim_listwise_planner import NavsimListwisePlanner
from mmdet3d.models.fbbev.planner_head.navsim_listwise_losses import listwise_losses, loss_gradients


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_identity():
    paths = ['configs/e2e/navsim_depth_listwise_scorer.json', 'env/e2e/listwise_runtime.py',
             'env/e2e/train_navsim_listwise.py', 'env/e2e/evaluate_navsim_listwise.py',
             'env/e2e/test_navsim_listwise_dynamic.py', 'env/tests/test_navsim_listwise_scorer.py',
             'mmdet3d/models/navsim_listwise_planner.py',
             'mmdet3d/models/fbbev/planner_head/navsim_listwise_scorer.py',
             'mmdet3d/models/fbbev/planner_head/navsim_listwise_losses.py']
    return {p: digest(p) for p in paths}


def save_checkpoint(path, model, ema, opt, config, update, epoch, sources, sampler_epoch):
    path = Path(path)
    part = path.with_suffix('.pth.part')
    torch.save(dict(schema=1, config=config, raw=model.state_dict(), ema=ema.state_dict(),
                    optimizer=opt.state_dict(), update=update, ema_updates=update, epoch=epoch,
                    sampler_epoch=sampler_epoch, source_sha256=sources,
                    frozen_checkpoint='epoch_8.pth EMA', torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()), part)
    os.replace(part, path)


def summarize_gate(rows, ranks, config, updates_per_epoch):
    steady = rows[10:]
    late = rows[49:100]
    norm_mean = {k: float(np.mean([r['gradient_norms'][k] for r in late])) for k in ('sub', 'rank', 'im')}
    ratio = norm_mean['rank'] / norm_mean['sub']
    ratios = [r['rank_sub_ratio'] for r in late]
    loss_trends = {}
    for k in ('sub', 'rank', 'im'):
        values = np.array([r['losses'][k] for r in rows])
        first, last = float(values[:20].mean()), float(values[-20:].mean())
        # Predeclared engineering gate: falling, or at most 5% relative drift
        # within the noisy first-100-update warmup. Report slope/individual data too.
        loss_trends[k] = dict(first20_mean=first, last20_mean=last,
                             slope=float(np.polyfit(np.arange(len(values)), values, 1)[0]),
                             normal=bool(last <= first * 1.05 + 1e-5))
    times = np.array([r['step_seconds_max_rank'] for r in steady])
    clean = np.array([r['production_seconds_max_rank'] for r in steady])
    return dict(updates=len(rows), global_batch=config['global_batch'], physical_gpus=config['physical_gpus'],
        stable_gradient_window=[50, 100], gradient_norm_means=norm_mean,
        rank_sub_ratio_of_means=ratio, rank_sub_mean_of_ratios=float(np.mean(ratios)),
        rank_sub_ratio_range=[min(ratios), max(ratios)], loss_trends=loss_trends,
        step_seconds=dict(mean=float(times.mean()), p50=float(np.median(times)), p95=float(np.quantile(times, .95))),
        production_step_seconds_mean=float(clean.mean()), updates_per_epoch=updates_per_epoch,
        train_epoch_seconds_estimate=float(clean.mean()) * updates_per_epoch,
        train_epoch_seconds_with_diagnostics=float(times.mean()) * updates_per_epoch,
        throughput_samples_per_second=config['global_batch'] / float(clean.mean()),
        ranks=ranks, finite=True, no_oom=True,
        rank_ratio_passed=.1 <= ratio <= 10., loss_trends_passed=all(t['normal'] for t in loss_trends.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/e2e/navsim_depth_listwise_scorer.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=['gate', 'train'], default='gate')
    parser.add_argument('--release', type=Path)
    parser.add_argument('--max-updates', type=int, default=100)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == 'gate' and args.max_updates not in (2, 100):
        raise ValueError('Stage 2 permits the two-step integration check or exactly 100 updates')
    if args.stage == 'train':
        if args.release is None:
            raise ValueError('Stage 3 requires a complete Stage 2 release artifact')
        release = read(args.release)
        if not release['passed'] or release['config_sha256'] != digest(args.config):
            raise ValueError('Invalid Stage 2 release')
        for p, sha in release['source_sha256'].items():
            if digest(p) != sha:
                raise ValueError(f'Stage 3 source changed after gate: {p}')
    args.out.mkdir(parents=True, exist_ok=True)
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    if world != 4:
        raise ValueError('Exactly four ranks and global batch 32 are required')
    device, proof = setup_device(config['seed'])
    dist.init_process_group('nccl')
    atomic_json(args.out / f'device_rank{rank}.json', proof)
    dataset = CanonicalDataset(config, 'train')
    model = NavsimListwisePlanner(load_generator(dataset.manifest['identity'], device)).to(device).train()
    if sum(p.numel() for p in model.scorer.parameters()) != config['scorer_parameters']:
        raise ValueError('Scorer parameter count drift')
    frozen_digest = state_digest(model.generator)
    ddp = DDP(model.scorer, device_ids=[device.index], broadcast_buffers=False)
    ema = copy.deepcopy(model.scorer).requires_grad_(False).eval()
    # Separate parameters avoid autograd.grad interacting with DDP's reducer.
    probe = copy.deepcopy(model.scorer).train() if args.stage == 'gate' else None
    # Same initialization across ranks, independent command-dropout streams.
    torch.manual_seed(config['seed'] + rank)
    opt = torch.optim.AdamW(model.scorer.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                 seed=config['seed'], drop_last=True)
    loader = DataLoader(dataset, batch_size=config['per_gpu_batch'], sampler=sampler, drop_last=True,
                        num_workers=config['workers_per_rank'], pin_memory=True, persistent_workers=True, prefetch_factor=2)
    updates_per_epoch = len(loader)
    writer = SummaryWriter(args.out / 'tb') if rank == 0 else None
    log = (args.out / 'iterations.jsonl').open('w') if rank == 0 else None
    sources = source_identity()
    if rank == 0:
        atomic_json(args.out / 'run.json', dict(stage=args.stage, config=config, source_sha256=sources,
            config_sha256=digest(args.config), samples=len(dataset), updates_per_epoch=updates_per_epoch,
            train_samples_per_epoch=updates_per_epoch * config['global_batch'],
            tail_policy='shuffle each epoch, drop final incomplete global batch; validation never pads/drops'))
    rows, update, best = [], 0, -float('inf')
    val_dataset = None
    torch.cuda.reset_peak_memory_stats(device)
    run_start = time.perf_counter()
    for epoch in range(config['epochs'] if args.stage == 'train' else 1):
        sampler.set_epoch(epoch)
        iterator = iter(loader)
        for _ in range(updates_per_epoch):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            x, labels, _indices = to_device(next(iterator), device)
            bev = model.frozen_bev(x)
            command_null = (torch.rand_like(x['command'][:, :1]) < config['command_dropout']).to(x['command'])
            diagnostic_seconds, norms = 0., {}
            if probe is not None:
                torch.cuda.synchronize(device)
                diag_start = time.perf_counter()
                probe.load_state_dict(model.scorer.state_dict(), strict=True)
                probe_output = probe(bev, labels['poses64'], x['ego_status'], x['command'], command_null)
                probe_losses = listwise_losses(probe_output, labels['metrics'], labels['ade'])
                for key in ('sub', 'rank', 'im'):
                    gradient = loss_gradients(probe_losses[key], list(probe.parameters()))
                    dist.all_reduce(gradient)
                    gradient.div_(world)
                    norms[key] = gradient.norm().item()
                del probe_output, probe_losses, gradient
                torch.cuda.synchronize(device)
                diagnostic_seconds = time.perf_counter() - diag_start
            opt.zero_grad(set_to_none=True)
            output = ddp(bev, labels['poses64'], x['ego_status'], x['command'], command_null)
            losses = listwise_losses(output, labels['metrics'], labels['ade'])
            losses['total'].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.scorer.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.scorer.parameters()):
                raise RuntimeError('Missing or nonfinite scorer gradient')
            if any(p.grad is not None for p in model.generator.parameters()) or any(m.training for m in model.generator.modules()):
                raise RuntimeError('Frozen generator entered training or received gradients')
            lr = learning_rate(update, config, updates_per_epoch)
            for group in opt.param_groups:
                group['lr'] = lr
            opt.step()
            with torch.no_grad():
                for dest, src in zip(ema.parameters(), model.scorer.parameters()):
                    dest.lerp_(src, 1 - config['ema_decay'])
            update += 1
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - start
            timing = torch.tensor([duration, duration - diagnostic_seconds, diagnostic_seconds], device=device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            values = torch.stack([v.detach() for v in losses.values()])
            dist.all_reduce(values)
            values.div_(world)
            if not torch.isfinite(values).all() or any(not math.isfinite(v) for v in norms.values()):
                raise RuntimeError('Nonfinite loss or component gradient')
            record = dict(update=update, epoch=epoch + 1, lr=lr,
                losses=dict(zip(losses, values.cpu().tolist())), gradient_norms=norms,
                total_gradient_norm=grad_norm.item(), step_seconds_max_rank=timing[0].item(),
                production_seconds_max_rank=timing[1].item(), gradient_diagnostic_seconds_max_rank=timing[2].item())
            if norms:
                record['rank_sub_ratio'] = norms['rank'] / max(norms['sub'], 1e-30)
            if rank == 0:
                log.write(json.dumps(record, allow_nan=False) + '\n')
                log.flush()
                rows.append(record)
                for k, v in record['losses'].items():
                    writer.add_scalar('loss/' + k, v, update)
                for k, v in norms.items():
                    writer.add_scalar('gradient/' + k, v, update)
                writer.add_scalar('gradient/total_before_clip', grad_norm.item(), update)
                if norms:
                    writer.add_scalar('gradient/rank_sub_ratio', record['rank_sub_ratio'], update)
                writer.add_scalar('time/step_max_rank', timing[0].item(), update)
                writer.add_scalar('optimizer/lr', lr, update)
                if update % 10 == 0 or update == 1:
                    print(record, flush=True)
            if args.stage == 'gate' and update >= args.max_updates:
                break
        if args.stage == 'gate':
            break
        # Full-val EMA only. Native controls are immutable references, not tuned.
        from env.e2e.evaluate_navsim_listwise import validate
        if val_dataset is None:
            val_dataset = CanonicalDataset(config, 'val')
        raw_scorer = model.scorer
        model.scorer = ema
        result, selected = validate(model, val_dataset, config, device)
        model.scorer = raw_scorer
        ema.eval()
        if rank == 0:
            baseline_path = args.release.parent / 'val_baselines.json'
            baselines = read(baseline_path)
            result['native_ddc0_imi003'] = baselines['native_ddc0_imi003']
            result.update(epoch=epoch + 1, update=update, weights='ema')
            atomic_json(args.out / f'val_epoch_{epoch+1}.json', result)
            np.savez(args.out / f'val_epoch_{epoch+1}.npz', tokens=np.asarray(val_dataset.tokens), **selected)
            score = result['scorer']['means']['PDMS']
            writer.add_scalar('val_ema/PDMS', score, update)
            for name in ('native_original', 'native_ddc0_imi003'):
                writer.add_scalar('val_baseline/' + name, result[name]['means']['PDMS'], update)
            save_checkpoint(args.out / f'epoch_{epoch+1}.pth', raw_scorer, ema, opt, config, update, epoch + 1, sources, epoch)
            if score > best:
                best = score
                save_checkpoint(args.out / 'best_ema.pth', raw_scorer, ema, opt, config, update, epoch + 1, sources, epoch)
                atomic_json(args.out / 'best.json', dict(epoch=epoch + 1, update=update, val_ema_PDMS=score))
        dist.barrier()
    after_digest = state_digest(model.generator)
    frozen_ok = after_digest == frozen_digest
    rank_result = dict(rank=rank, actual_device_nodes=verify_device_nodes(), frozen_bit_exact=frozen_ok,
        frozen_sha256_before=frozen_digest, frozen_sha256_after=after_digest,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device), peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        seconds=time.perf_counter() - run_start)
    rank_results = [None] * world
    dist.all_gather_object(rank_results, rank_result)
    if not all(r['frozen_bit_exact'] for r in rank_results):
        raise RuntimeError('Frozen state drift after training')
    if rank == 0:
        save_checkpoint(args.out / 'final.pth', model.scorer, ema, opt, config, update, epoch + 1, sources, epoch)
        if args.stage == 'gate' and update == 100:
            summary = summarize_gate(rows, rank_results, config, updates_per_epoch)
            summary['passed'] = summary['rank_ratio_passed'] and summary['loss_trends_passed']
            atomic_json(args.out / 'training_gate.json', summary)
            print(summary, flush=True)
        atomic_json(args.out / 'completed.json', dict(stage=args.stage, updates=update, ranks=rank_results, source_sha256=sources))
        writer.close()
        log.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
