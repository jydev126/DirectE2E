"""V5-C training and isolated 100-update DDP gate on the immutable V5-B full dataset."""
import argparse
import copy
from datetime import timedelta
import json
import math
from pathlib import Path
import time

import torch
from torch import distributed as dist
from torch.utils.data import DataLoader

from env.e2e.v4_data import V4Dataset
from env.e2e import v5b_train as base
from env.e2e.v5b_train import KEYS, blind_probe, norm, rate, sampling_probe, training_forward
from env.e2e.v5c_common import (CACHE, WAIVER, WORK, audit, cache_binding, check_outputs, config, epoch_indices,
                                 gate_indices, move, planner_type, read, save, setup, sha, source_hashes,
                                 tested_sources, verify_device_nodes)
from env.navsim.training_monitor import TrainingMonitor


class PackedDataset(base.PackedDataset):
    """Inherit only the per-record CRC/schema reader and V4 label join. Never open a gate cache."""
    def __init__(self, cfg, split):
        self.split = split
        self.dataset = V4Dataset(read(cfg['v4_config']), split)
        self.records = read(CACHE/f'full_{split}.json')['records']
        if len(self.records) != len(self.dataset):
            raise ValueError('Incomplete frame index')


def release(path, full=False, *, coverage=False):
    cfg = config(path)
    units = read(WORK/'units.json')
    sources = source_hashes(path)
    expected = tested_sources(sources) if full else sources
    if (not units['passed'] or units['sources'] != expected or not units['pytorch']['selection_verified']
            or units['tests'] != len(set(units['names'])) or units['tests'] < 28):
        raise RuntimeError('Missing, stale or incomplete V5-C CPU tests')
    v4 = read(cfg['v4_config'])
    files = [WORK/'units.json', WORK/'val_probe.json',
             Path(v4['cache'])/'identity.json', Path(v4['cache'])/'sample_weight.npy',
             Path(v4['road_cache'])/'manifest.json', Path(v4['metric_index']),
             Path('work_dirs/navsim/v2a/physical_device_guard.json')]
    if full:
        files.append(WORK/'gate/summary.json')
        if WAIVER.exists():
            files.append(WAIVER)
    return {**sources, **cache_binding(cfg, coverage=coverage), **{str(f): sha(f) for f in files}}


def require_gate(path, current=None):
    gate = WORK/'gate'
    summary = read(gate/'summary.json')
    rows = [json.loads(r) for r in (gate/'iterations.jsonl').read_text().splitlines()]
    peers = [read(gate/f'rank_{i}.json') for i in range(4)]
    decision = gate_decision(rows, peers)
    if current is None:
        current = release(path, full=True)
    baseline = {k: v for k, v in current.items() if k not in (str(gate/'summary.json'), str(WAIVER))}
    waived = str(WAIVER) in current
    if waived:
        live = source_hashes(path)
        if ((WORK/'gate.exit').read_text().strip() != '1'
                or current[str(WAIVER)] != sha(WAIVER) or current[str(gate/'summary.json')] != sha(gate/'summary.json')
                or any(current[k] != v for k, v in live.items())):
            raise RuntimeError('Stale Stage 3 release')
        baseline.update(tested_sources(live))
    if (any(summary[k] != v for k, v in decision.items())
            or summary['release'] != read(gate/'release.json') or summary['release'] != baseline
            or summary['log_sha256'] != sha(gate/'iterations.jsonl')
            or summary['test_sha256'] != sha('env/e2e/test_v5c.py')):
        raise RuntimeError('Missing or stale V5-C gate')
    failed = {k for k, ok in decision['checks'].items() if not ok}
    if waived:
        if failed != {'veh_stable'} or decision['passed']:
            raise RuntimeError('Only the original veh_stable failure is waived')
        print('Stage 3 waiver: veh_stable', read(WAIVER)['stage3_commit'], flush=True)
    elif failed or not decision['passed']:
        raise RuntimeError('Failed V5-C gate without waiver')


def gate_decision(rows, peers):
    decision = base.gate_decision(rows, peers)
    checks = decision['checks']
    checks['encoder_grad'] = all(math.isfinite(r['encoder_grad']) and r['encoder_grad'] > 0 for r in rows)
    checks['deterministic'] &= all(p['cudnn_deterministic'] for p in peers)
    checks['finite'] &= all(math.isfinite(x) for r in rows for x in r.values())
    decision['passed'] = all(checks.values())
    return decision


def planner_attention(net):
    layers = [*net.layers, *net.scorer.blocks]
    params = [p for layer in layers for p in layer.cross.parameters()]
    if len(layers) != 5 or len(params) != 20:
        raise ValueError('Expected five packed QKV and output projections')
    return params


def groups(net):
    fast = set(planner_attention(net))
    for module in (net.vis_proj, net.encoder, net.sampler, net.scorer.global_embed):
        fast.update(module.parameters())
    a, b = [], []
    for param in net.parameters():
        (a if param in fast else b).append(param)
    if len(b) != 205 or len(a) != len(fast):
        raise ValueError('Invalid V5-C optimizer groups')
    return a, b


def build(cfg, ckpt):
    if sha(ckpt) != cfg['v4_ema_sha256']:
        raise ValueError('Wrong V4 checkpoint')
    state = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    if state['epoch'] != 8 or state['config'] != read(cfg['v4_config']):
        raise ValueError('Unexpected V4 config or epoch')
    model = planner_type()(state['config']['energy'])
    model.load_planner(state['ema'])
    return model


def resume_epoch(out, cfg, provenance, model, ema, opt, rank):
    """Resume only an atomically committed epoch. Re-run any interrupted next epoch."""
    from env.e2e.v5c_val import restore_curve
    state = torch.load(out/'last.ckpt', map_location='cpu', weights_only=False)
    if (state['release'] != provenance or state['config'] != cfg or state['step'] != state['epoch']*2660
            or state['epoch'] >= cfg['epochs'] or (out/'completed.json').exists()):
        raise ValueError('Invalid resume boundary')
    model.load_state_dict(state['raw'], strict=True)
    ema.load_state_dict(state['ema'], strict=True)
    opt.load_state_dict(state['optimizer'])
    if rank == 0:
        restore_curve(out, state)
        log = out/'iterations.jsonl'
        lines = log.read_text().splitlines(keepends=True)
        step = state['step']
        if len(lines) < step or json.loads(lines[step-1])['step'] != step:
            raise ValueError('Incomplete training log')
        if len(lines) > step:
            log.replace(out/f'interrupted_{time.time_ns()}.jsonl')
            log.write_text(''.join(lines[:step]))
    dist.barrier()
    return state['epoch']


def train(path, ckpt, stage, resume=False):
    cfg = config(path)
    probe = stage == 'gate'
    if resume and probe:
        raise ValueError('The gate must start from V4')
    out = WORK/stage
    out.mkdir(exist_ok=True, parents=True)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('nccl', timeout=timedelta(hours=3))
    if rank == 0:
        current = release(path, full=not probe, coverage=True)
        from env.e2e.v5c_val import val_batch
        val_batch(cfg)
        if not probe:
            require_gate(path, current)
        if resume:
            if current != read(out/'release.json'):
                raise ValueError('Resume source drift')
        else:
            if (out/'iterations.jsonl').exists() or (out/'last.ckpt').exists():
                raise FileExistsError('Existing run, refusing to overwrite')
            save(out/'release.json', current)
    dist.barrier()
    provenance = read(out/'release.json')
    net = build(cfg, ckpt).to(device)
    names = audit(net)
    proof.update(modules_checked=len(names), sampling=sampling_probe(device), indices=[])
    a, b = groups(net)
    cross = planner_attention(net)
    proof.update(group_a=len(a), group_b=len(b), trainable=sum(p.numel() for p in net.parameters()))
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=a, lr=cfg['lr']), dict(params=b, lr=cfg['backbone_lr'])],
                            weight_decay=cfg['weight_decay'])
    first = resume_epoch(out, cfg, provenance, net, ema, opt, rank) if resume else 0
    step = first*2660
    if rank == 0:
        stream = (out/'iterations.jsonl').open('a' if resume else 'x', buffering=1)
        save(out/'modules.json', names)
        print('parameter tensors A/B', len(a), len(b), flush=True)
    save(out/f'rank_{rank}.json', proof)
    monitor = TrainingMonitor(out, device, rank, 4)
    data = PackedDataset(cfg, 'train')
    indices = (gate_indices() if probe else epoch_indices(first))[rank::4]
    # Worker creation must not advance the planner's dropout RNG on resume.
    options = dict(batch_size=8, num_workers=cfg['workers'],
                   pin_memory=True, persistent_workers=True,
                   generator=torch.Generator().manual_seed(0))
    loader = DataLoader(data, sampler=indices, **options)
    if len(loader) != (100 if probe else 2660):
        raise ValueError('Wrong number of updates')
    if not probe:
        from env.e2e.v5c_val import validate, val_batch
        val = PackedDataset(cfg, 'val')
        val_loader = DataLoader(val, sampler=range(rank, len(val), 4),
                                **dict(options, num_workers=cfg['val_workers'], batch_size=val_batch(cfg), prefetch_factor=1))
    rows = []
    dist.barrier()
    for epoch in range(first+1, 2 if probe else cfg['epochs']+1):
        if not probe:
            indices[:] = epoch_indices(epoch-1)[rank::4]
        torch.manual_seed(4*(epoch-1)+rank)
        ddp.train()
        start = time.monotonic()
        for x, y in loader:
            if probe:
                proof['indices'].extend(y['index'].tolist())
            x, y = move(x, device), move(y, device)
            factor = rate(step, cfg)
            step += 1
            for group, key in zip(opt.param_groups, ('lr', 'backbone_lr'), strict=True):
                group['lr'] = cfg[key]*factor
            opt.zero_grad(set_to_none=True)
            pred, raw, loss = training_forward(ddp, x, y, cfg)
            values = torch.stack([loss.detach(), *[raw[k].detach() for k in KEYS]])
            dist.all_reduce(values)
            values /= 4
            monitor.check_finite(values, step, epoch)
            loss.backward()
            ga, gb = norm(a), norm(b)
            gradients = dict(grad_a=ga, grad_b=gb, ratio=ga/gb, sampler_grad=norm(net.sampler.parameters()),
                             encoder_grad=norm(net.encoder.parameters()),
                             attention_grad=norm(cross), projection_grad=norm(net.vis_proj.parameters()))
            gradients['grad_preclip'] = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['grad_clip'])
            norms = torch.stack(list(gradients.values()))
            monitor.check_finite(norms, step, epoch, 'gradients')
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.-cfg['ema_decay'])
            valid = check_outputs(pred) & (norms > 0).all()
            if probe:
                valid = valid & torch.stack([torch.isfinite(p.detach()).all() for p in net.parameters()]).all()
                verify_device_nodes()
            peak = torch.cuda.max_memory_allocated()/2**30
            health = torch.stack([(~valid).float(), ga.new_tensor(peak)])
            dist.all_reduce(health, op=dist.ReduceOp.MAX)
            if health[0] or health[1] >= cfg['peak_gib']:
                monitor.stop('output_gradient_or_memory', step, epoch, details={'health': health.tolist()})
            if rank == 0:
                fields = dict(zip(['total', *['raw/'+k for k in KEYS]], values.tolist()))
                fields.update(zip(gradients, norms.tolist()))
                fields.update(lr_a=opt.param_groups[0]['lr'], lr_b=opt.param_groups[1]['lr'],
                              peak_gib=float(health[1]))
                row = dict(step=step, epoch=epoch, finite=True, seconds=time.monotonic()-start, **fields)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                for key, value in fields.items():
                    monitor.writer.add_scalar(key if key.startswith('raw/') else 'train/'+key, value, step)
                if probe:
                    rows.append(row)
                if step <= 2 or step % 20 == 0:
                    print(json.dumps(row), flush=True)
                    monitor.writer.flush()
            del pred, raw, loss
        if probe:
            torch.cuda.synchronize(device)
            proof['seconds'] = time.monotonic()-start
            proof['blind'] = blind_probe(net, x)
            proof['reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
            proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
            save(out/f'rank_{rank}.json', proof)
            dist.barrier()
            if rank == 0:
                stream.close()
                if provenance != release(path):
                    raise RuntimeError('Source or inputs changed during gate')
                summary = gate_decision(rows, [read(out/f'rank_{i}.json') for i in range(4)])
                summary.update(release=provenance, log_sha256=sha(out/'iterations.jsonl'),
                               test_sha256=sha('env/e2e/test_v5c.py'))
                save(out/'summary.json', summary)
                for k, value in proof['blind'].items():
                    monitor.writer.add_scalar('blind/'+k, value, step)
                print(json.dumps(summary['checks']), flush=True)
            dist.barrier()
            break
        validate(net, ema, opt, val_loader, device, cfg, out, epoch, step, monitor.writer)
    monitor.close()
    if rank == 0 and not probe:
        stream.close()
    dist.destroy_process_group()
    if probe and not read(out/'summary.json')['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--stage', choices=('gate', 'train'), required=True)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    train(a.config, a.ckpt, a.stage, a.resume)
