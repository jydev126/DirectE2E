"""Four-rank V4-A. Only the reviewed frozen Step 4 may use exclusive NCCL."""
import argparse
import copy
from datetime import timedelta
import json
import os
import time

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.v4_runtime import move, setup, training_forward
from env.e2e.v4_train import epoch_indices, rate
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_devices import exclusive_idle, verify_exclusive_worker
from env.e2e.v4a_gate import blind, groups, norm, summarize
from env.e2e.v4a_policy import (A, AUTO, KEYS, SUFFIX, check_selection, decide, gate, protected,
                                 read, root, save, sha, verify_training_code)
from env.e2e.v4a_runtime import build, config, optimizer, sources
from env.e2e.v4a_validate import ValImages, end_epoch, replay_best
from env.navsim.device_guard import verify_device_nodes
from env.navsim.train import update_ema
from env.navsim.training_monitor import TrainingMonitor


def contract(stage, mode):
    cfg = config(mode)
    units = read(AUTO/'units.json')
    if (not units['passed'] or not units['forward_equivalent'] or units['sources'] != sources()
            or not all(units['modes'][m]['passed'] for m in SUFFIX)
            or cfg['seed'] != 0 or cfg['epochs'] != 12 or cfg['amp'] or cfg['v4a']['variant'] != 'small'
            or cfg['per_device_batch_size'] != 8 or cfg['global_batch_size'] != 32):
        raise ValueError('Unverified configuration or units')
    if protected() != read(AUTO/'protected.json'):
        raise ValueError('Reference drift')
    preflight = AUTO/f'preflight_{stage}_{SUFFIX[mode]}.json'
    check = read(preflight)
    decision = check_selection(mode) if stage == 'train' else {}
    reviewed = 'manual_override' in decision
    backend = 'nccl' if reviewed else 'gloo'
    if (not check['passed'] or check['stage'] != mode or check['backend'] != backend
            or [d['physical'] for d in check['devices']] != [4, 5, 6, 7]
            or not 0 <= time.time()-check['time'] <= 900):
        raise RuntimeError('Missing, stale or invalid device preflight')
    code = read(AUTO/('train_sources.json' if reviewed else 'sources.json'))
    if reviewed:
        if not check['exclusive'] or not exclusive_idle(check['devices'], check['peers']):
            raise RuntimeError('NCCL requires an idle device group')
        verify_training_code(code)
    elif any(sha(k) != v for k, v in code.items()):
        raise ValueError('Pipeline source drift')
    release = dict(config=cfg, sources=units['sources'], code=code, units=sha(AUTO/'units.json'),
                   preflight=sha(preflight), backend=backend, stage=stage, mode=mode)
    if stage == 'train':
        gate_release = read(gate(mode)/'release.json')
        if any(gate_release[k] != release[k] for k in ('config', 'sources', 'units')):
            raise ValueError('Different gate and training release')
        if not reviewed and gate_release['code'] != code:
            raise ValueError('Different gate and training source code')
        release['gate_release_sha256'] = sha(gate(mode)/'release.json')
        release['decision'] = sha(AUTO/'decision.json')
    elif mode != A:
        from env.e2e.v4a_policy import evidence
        if evidence(A)['action'] != 'try_stage4':
            raise RuntimeError('Stage 4 fallback unauthorized')
    return cfg, release, units, check


def record_step(monitor, stream, row, probe):
    step = row['update']
    stream.write(json.dumps(row, allow_nan=False)+'\n')
    if probe or step <= 20 or step % 20 == 0:
        for k, v in dict(**row['losses'], total=row['total'], lr=row['lr'], grad=row['grad_preclip']).items():
            monitor.writer.add_scalar('train/'+k, v, step)
        for k, v in row['grads'].items():
            monitor.writer.add_scalar('grad/'+k, v, step)
    if step == 1 or step % (10 if probe else 20) == 0:
        print(json.dumps(row), flush=True)
        monitor.writer.flush()


def finalize_gate(out, rows, model, x, proof, observed, elapsed):
    rank = dist.get_rank()
    proof.update(indices=observed, seconds=elapsed, allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    assert len(x['front']) == len(x['images']) == 8
    proof.update(blind=blind(model, x), nodes=verify_device_nodes(), blind_indices=observed[-8:])
    save(out/f'rank_{rank}.json', proof)
    dist.barrier()
    if rank == 0:
        ranks = [read(out/f'rank_{i}.json') for i in range(4)]
        report = summarize(rows, ranks, out)
        if not report['checks']['train_order'] or not report['checks']['physical']:
            raise ValueError('Incomparable gate')
        result = decide(model.backbone_mode, rows, ranks)
        # The legacy nonzero check is inapplicable to an intentionally frozen backbone.
        report.update(decision=result, passed=result['passed'], checks=result['checks'], blind_frames=32)
        save(out/'summary.json', report)
        print(json.dumps(result), flush=True)
    dist.barrier()


def run(stage, mode):
    cfg, release, units, check = contract(stage, mode)
    probe = stage == 'gate'
    out = gate(mode) if probe else root(mode)/'train'
    device, proof = setup()
    rank = device.index
    free = torch.cuda.mem_get_info(device)[0]/2**30
    if (free < check['minimum_free_gib'] or check['devices'][rank]['uuid'] != proof['uuid']
            or int(os.environ['WORLD_SIZE']) != 4 or int(os.environ['RANK']) != rank):
        raise RuntimeError('Insufficient free memory or rank/device mismatch')
    backend = release['backend']
    if backend == 'nccl':
        verify_exclusive_worker(int((AUTO/'train.pid').read_text()), free, check['devices'][rank]['capacity_gib'])
    dist.init_process_group(backend=backend, timeout=timedelta(hours=3))
    assert dist.get_backend() == backend and dist.get_world_size() == 4 and rank == dist.get_rank()
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic
    assert torch.get_default_dtype() == torch.float32
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        stream = (out/'iterations.jsonl').open('x', buffering=1)
        save(out/'release.json', release)
    dist.barrier()
    proof.update(backend=dist.get_backend(), mode=mode, tf32=True, deterministic=True, initial_free_gib=free,
                 exclusive=check.get('exclusive', False), launcher_pid=os.getppid())
    save(out/f'rank_{rank}.json', proof)
    monitor = TrainingMonitor(out, device, rank, 4)
    data = V4ADataset(cfg, 'train')
    assert len(data) == 85109
    indices = epoch_indices(len(data), 0, rank)
    per_epoch = len(indices)//8
    assert per_epoch == 2660
    if probe:
        indices = indices[:800]
    loader = DataLoader(data, sampler=indices, batch_size=8, num_workers=cfg['workers'],
                        pin_memory=True, prefetch_factor=cfg['prefetch_factor'], persistent_workers=True)
    if not probe:
        val = ValImages(cfg, 'val')
        assert len(val) == 18179
        val_loader = DataLoader(val, sampler=range(rank, len(val), 4), batch_size=8, num_workers=4,
                                pin_memory=True, prefetch_factor=2)
    model = build(cfg).to(device)
    assert model.img_backbone.audit in [{k: v for k, v in d.items() if k != 'shapes'} for d in units['weights']]
    net = DistributedDataParallel(model, device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer(model, cfg)
    trainable = [p for group in opt.param_groups for p in group['params']]
    assert set(trainable) == {p for p in model.parameters() if p.requires_grad}
    params = groups(model)
    rows = []
    step = 0
    for epoch in range(1, 2 if probe else cfg['epochs']+1):
        if not probe:
            indices[:] = epoch_indices(len(data), epoch-1, rank)
        observed = []
        net.train()
        assert not model.img_backbone.training
        torch.manual_seed(4*(epoch-1)+rank)
        dist.barrier()
        torch.cuda.synchronize()
        start = tic = time.perf_counter()
        for batch in loader:
            step += 1
            observed.extend(batch[1]['index'].tolist())
            x, y = move(batch, device)
            pred, raw, weighted = training_forward(net, model, x, y, cfg)
            total = sum(weighted.values())
            stats = torch.stack([total.detach(), *[raw[k].detach() for k in KEYS]])
            dist.all_reduce(stats)
            stats /= 4
            monitor.check_finite(stats, step, epoch)
            total.backward()
            if any((p.grad is not None) != p.requires_grad for p in model.parameters()):
                raise RuntimeError('Gradient routing invariant broken')
            extra = 0.
            values = {}
            if probe or step <= 20 or step % 100 == 0:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                grads = torch.stack([norm(g) if any(p.requires_grad for p in g) else total.new_zeros(())
                                     for g in params.values()])
                monitor.check_finite(grads, step, epoch, phase='module_grad')
                values = dict(zip(params, grads.tolist()))
                if step in (1, 100):
                    proof[f'grads_{step}'] = values
                torch.cuda.synchronize()
                extra = time.perf_counter()-begin
            grad = torch.nn.utils.clip_grad_norm_(trainable, cfg['grad_clip'])
            monitor.check_finite(grad, step, epoch, phase='gradient')
            factor = rate(step-1, per_epoch*cfg['epochs'], cfg)
            for group, name in zip(opt.param_groups, ('lr', 'backbone_lr')):
                group['lr'] = cfg[name]*factor
            opt.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema, model, cfg['ema_decay'])
            if probe or step <= 100 or step % 100 == 0:
                verify_device_nodes()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-tic
            timing = torch.tensor([elapsed, elapsed-extra, torch.cuda.max_memory_allocated()/2**30,
                                   torch.cuda.max_memory_reserved()/2**30], device=device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            if rank == 0:
                dt, prod, peak, reserved = timing.tolist()
                row = dict(update=step, epoch=epoch, timestamp=time.time(), finite=True, total=stats[0].item(),
                           losses=dict(zip(KEYS, stats[1:].tolist())), grads=values, grad_preclip=grad.item(),
                           lr=cfg['lr']*factor, backbone_lr=cfg['backbone_lr']*factor, step_seconds=dt,
                           production_seconds=prod, peak_allocated_gib=peak, peak_reserved_gib=reserved)
                record_step(monitor, stream, row, probe)
                if probe:
                    rows.append(row)
            del batch, pred, y, raw, weighted, total
            if not probe or step != 100:
                del x
            tic = time.perf_counter()
        assert observed == indices
        if probe:
            assert step == 100
            finalize_gate(out, rows, model, x, proof, observed, time.perf_counter()-start)
            break
        assert step == epoch*per_epoch
        end_epoch(model, ema, opt, val_loader, device, cfg, epoch, step, monitor.writer, release)
    if not probe:
        assert step == 31920
        replay_best(ema, val_loader, device, cfg, release)
    verify_device_nodes()
    monitor.close()
    if rank == 0:
        stream.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['gate', 'train'], required=True)
    parser.add_argument('--mode', choices=SUFFIX, required=True)
    args = parser.parse_args()
    run(args.stage, args.mode)
