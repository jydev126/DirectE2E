"""Fresh, identical seed-0 starts for the 100-update probe and 12-epoch training."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from env.navsim.device_guard import verify_device_nodes
from env.navsim.train import update_ema
from env.navsim.training_monitor import TrainingMonitor
from env.navsim.visual_config import visual_identity
from env.e2e.v3_data import read, save, sha
from env.e2e.v4_data import V4Dataset
from env.e2e.v4_gate import GATE, KEYS, decide
from env.e2e.v4_runtime import setup, build, move, training_forward
from env.e2e.v4_val import validate


def epoch_indices(n, epoch, rank, world=4, batch=8):
    # Cover every training frame. Pad only the final global batch with 11 shuffled frames.
    order = torch.randperm(n, generator=torch.Generator().manual_seed(epoch)).tolist()
    order += order[:(-n) % (world * batch)]
    return order[rank::world]


def norms(parts, out):
    squared = []
    for k in KEYS:
        # Depth is upstream of F_bev. Its shared activation is the current sweep depth distribution.
        activation = out['depth' if k == 'depth' else 'bev']
        grad, = torch.autograd.grad(parts[k], activation, retain_graph=True)
        squared.append(grad.detach().square().sum())
    value = torch.stack(squared)
    dist.all_reduce(value)
    result = value.sqrt() / dist.get_world_size()
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite branch gradient')
    return dict(zip(KEYS, result.tolist()))


def rate(step, total, cfg):
    warm = cfg['warmup_steps']
    low = cfg['minimum_lr_ratio']
    if step < warm:
        return (step+1)/warm
    return low + (1.-low)*(1.+math.cos(math.pi*(step-warm)/(total-warm-1)))/2.


def train(args):
    cfg = read(args.config)
    assert args.work==Path(cfg['work_dir'])==Path('work_dirs/e2e/navsim_v4_kinematic')
    assert args.eval==Path(cfg['eval_dir'])==Path('eval_results/e2e/navsim_v4_kinematic')
    gate_dir = args.work / GATE
    release = read(gate_dir / 'release.json')
    if release['config_sha256'] != sha(args.config) or release['nuimages_sha256'] != sha(args.nuimages):
        raise ValueError('Source or initialization drift')
    assert sha(args.work/'gate_a/summary.json')==release['gate_a']
    assert sha(Path(cfg['road_cache'])/'manifest.json')==release['road_manifest']
    assert all(sha(k)==v for k,v in release['source_sha256'].items())
    units = read(gate_dir / 'units.json')
    if not units['passed'] or release['unit_sha256'] != sha(gate_dir / 'units.json'):
        raise ValueError('Units not verified')
    probe = args.stage == GATE
    if not probe and not read(gate_dir / 'summary.json')['passed']:
        raise RuntimeError('Gate failed')
    device, proof = setup()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4 and rank == device.index
    out = args.work / args.stage
    out.mkdir(parents=True, exist_ok=True)
    save(out / f'device_rank{rank}.json', proof)
    if rank == 0:
        stream = (out / 'iterations.jsonl').open('x', buffering=1)
    dist.barrier()
    monitor = TrainingMonitor(out, device, rank, world)
    trainset = V4Dataset(cfg, 'train')
    indices = epoch_indices(len(trainset), 0, rank)
    options = dict(batch_size=8, num_workers=cfg['workers'], persistent_workers=True,
                   prefetch_factor=cfg['prefetch_factor'], pin_memory=True)
    loader = DataLoader(trainset, sampler=indices, **options)
    assert len(loader) == 2660
    if not probe:
        val = V4Dataset(cfg, 'val')
        val_loader = DataLoader(val, sampler=range(rank, len(val), world), **options)
    model = build(cfg, args.nuimages).to(device)
    ddp = DistributedDataParallel(model, device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')]),
              dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad])]
    opt = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    visual, visual_sha = visual_identity(cfg['visual_config'])
    max_steps = cfg['epochs'] * len(loader)
    rows = []
    step = 0
    dist.barrier()
    for epoch in range(cfg['epochs']):
        indices[:] = epoch_indices(len(trainset), epoch, rank)
        torch.manual_seed(epoch*world + rank)
        ddp.train()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for batch in loader:
            x, y = move(batch, device)
            assert len(x['images']) == 8
            pred, raw, weighted = training_forward(ddp, model, x, y, cfg)
            total = sum(weighted.values())
            stats = torch.stack([total.detach(), *[raw[k].detach() for k in KEYS]])
            dist.all_reduce(stats)
            stats /= world
            monitor.check_finite(stats, step+1, epoch+1)
            extra = 0.
            raw_grad, weighted_grad = {}, {}
            if probe and step+1 >= 50:
                torch.cuda.synchronize()
                tic = time.perf_counter()
                raw_grad = norms(raw, pred)
                weighted_grad = {k:v*cfg['loss_weights'][k] for k,v in raw_grad.items()}
                torch.cuda.synchronize()
                extra = time.perf_counter() - tic
            total.backward()
            missing = [n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f'Disconnected parameters: {missing}')
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            monitor.check_finite(norm, step+1, epoch+1, phase='gradient')
            factor = rate(step, max_steps, cfg)
            for group, key in zip(opt.param_groups, ('lr','backbone_lr')):
                group['lr'] = cfg[key]*factor
            opt.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema, model, cfg['ema_decay'])
            step += 1
            if probe or step <= 100 or step % 100 == 0:
                verify_device_nodes()
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            timing = torch.tensor([duration, duration-extra, extra, torch.cuda.max_memory_allocated()/2**20,
                                   torch.cuda.max_memory_reserved()/2**20], device=device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            if rank == 0:
                dt, prod, diag, allocated, reserved = timing.tolist()
                losses = dict(zip(KEYS, stats[1:].tolist()))
                record = dict(timestamp=time.time(), epoch=epoch+1, update=step, lr=opt.param_groups[0]['lr'], losses=losses,
                              total=stats[0].item(), grad_preclip=norm.item(), finite=True,
                              raw_grad=raw_grad, weighted_grad=weighted_grad, step_seconds=dt,
                              production_seconds=prod, probe_seconds=diag, allocated_mib=allocated, reserved_mib=reserved)
                if weighted_grad:
                    record['ratio'] = {k:v/max(weighted_grad['rec'], 1e-30) for k,v in weighted_grad.items()}
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                if probe:
                    rows.append(record)
                if probe or step % 20 == 0:
                    writer = monitor.writer
                    for k,v in dict(**losses, total=record['total'], lr=record['lr'], grad=norm.item()).items():
                        writer.add_scalar('train/'+k, v, step)
                    for k,v in weighted_grad.items():
                        writer.add_scalar('grad/'+k, v, step)
                        writer.add_scalar('ratio/'+k, record['ratio'][k], step)
                    if step == 100:
                        writer.flush()
                if step <= 2 or step % 20 == 0:
                    print(json.dumps(record), flush=True)
            del pred, raw, weighted, total, batch, x, y
            if probe and step == 100:
                break
            start = time.perf_counter()
        dist.barrier()
        if probe:
            if rank == 0:
                proofs = [read(out / f'device_rank{i}.json') for i in range(world)]
                decision = decide(rows, units, proofs, len(loader))
                save(out / 'summary.json', decision)
                print(json.dumps(decision), flush=True)
            break
        for buf in ema.buffers():
            dist.broadcast(buf, 0)
        ep = epoch + 1
        assert step == ep * len(loader)
        target = out / f'epoch_{ep}.pth'
        digest = None
        if rank == 0:
            tmp = target.with_suffix('.partial')
            torch.save(dict(config=cfg, resolved_visual_config=visual, visual_config_sha256=visual_sha,
                            model=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                            step=step, epoch=ep, ema_updates=step, identity=release), tmp)
            tmp.replace(target)
            digest = sha(target)
            save(target.with_suffix('.json'), dict(epoch=ep, step=step, sha256=digest))
        dist.barrier()
        if ep in cfg['val_epochs']:
            metrics = validate(ema, val_loader, device, ep, args.eval, digest, release['audit']['manifests']['val'])
            if rank == 0:
                print(json.dumps(metrics), flush=True)
                for k,v in metrics.items():
                    if isinstance(v, (int,float)):
                        monitor.writer.add_scalar('val/'+k, v, step)
                for k,v in metrics['failure'].items():
                    monitor.writer.add_scalar('val/failure_'+k, v, step)
                    if metrics['auc'][k]['frame'] is not None:
                        monitor.writer.add_scalar('val/auc_'+k, metrics['auc'][k]['frame'], step)
                monitor.writer.flush()
    verify_device_nodes()
    monitor.close()
    dist.barrier()
    if rank == 0:
        stream.close()
        if not probe:
            assert step == max_steps
            save(out/'completed.json', dict(epoch=ep, updates=step, ema_updates=step))
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('config','work','eval','nuimages'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--stage', choices=(GATE,'train'), required=True)
    train(p.parse_args())
