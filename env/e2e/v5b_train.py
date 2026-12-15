"""V5-B gate and full DDP training. A gate never supplies model or optimizer state."""
import argparse
import copy
from datetime import timedelta
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, Dataset

from env.e2e.build_v5b_cache import CACHE, cache_identity, frame_path, read_packed
from env.e2e.v3_data import manifest
from env.e2e.v4_data import V4Dataset
from env.e2e.v4_gate import trend
from env.e2e.v5b_common import (STEPS, WORK, audit, check_outputs, config, epoch_indices, gate_indices,
                                 move, planner_type, read, require_units, save, setup, sha, source_hashes,
                                 verify_device_nodes, verify_proofs)
from env.navsim.training_monitor import TrainingMonitor

KEYS = ('rec', 'road', 'veh', 'smooth', 'scorer')
GATE_SHA = 'df0d24a02c2756455584c6142b19d60d3f950ee56b8d28008db62be106188d8d'
SNAPSHOT = '4df356e65e135805d40d58e0a917f7d7c71b7b0e'
DEPLOY = WORK/'stage3.json'


class PackedDataset(Dataset):
    def __init__(self, cfg, split, gate=False):
        self.split = split
        self.dataset = V4Dataset(read(cfg['v4_config']), split)
        rows = manifest(cfg['manifests'], split)
        stage = 'gate' if gate else 'full'
        indices = gate_indices() if gate else list(range(len(rows)))
        info = read(CACHE/f'{stage}_{split}.json')
        if not gate:
            check_verified_cache(split)
        self.records = info['records']
        if (info['binding'] != sha(CACHE/'identity.json') or not verify_proofs(info['devices'])
                or len(self.records) != len(indices)):
            raise ValueError('Invalid cache binding or incomplete coverage')
        for i, r in zip(indices, self.records, strict=True):
            if r['index'] != i or r['token'] != rows[i]['token'] or r['kept'] <= 0:
                raise ValueError('Token order mismatch')
        if stage == 'full' and split == 'train':
            gate_rows = read(CACHE/'gate_train.json')['records']
            if any(self.records[r['index']] != r for r in gate_rows):
                raise ValueError('The full cache must preserve every gate record')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        token, history, target = self.dataset.record(r['index'])
        if token != r['token']:
            raise ValueError('Index join failed')
        frame = history[-1]
        x = read_packed(frame_path(self.split, token), token)
        x.update(ego_status=np.asarray(frame['ego_dynamic_state'], np.float32),
                 command=np.asarray(frame['driving_command'], np.float32))
        if self.split == 'val':
            return x, idx
        return x, self.dataset.labels(r['index'], torch.from_numpy(target))


def check_verified_cache(split):
    proof = read(CACHE/'verified.json')
    if (proof['frames'] != 103288 or proof['deploy'] != sha(DEPLOY)
            or proof['identity'] != sha(CACHE/'identity.json')
            or proof['benchmark'] != sha(CACHE/'benchmark.json')
            or proof['manifests'][split] != sha(CACHE/f'full_{split}.json')):
        raise ValueError('Missing or stale full-cache integrity scan')


def inputs(cfg):
    v4 = read(cfg['v4_config'])
    files = [WORK/'units.json', WORK/'raw_audit.json', CACHE/'identity.json', CACHE/'gate_train.json',
             Path(v4['cache'])/'identity.json', Path(v4['cache'])/'sample_weight.npy',
             Path(v4['road_cache'])/'manifest.json', Path(v4['metric_index']),
             Path('work_dirs/navsim/v2a/physical_device_guard.json')]
    return {str(f): sha(f) for f in files}


def deployment(path):
    """The gate is immutable. Seal only reviewed scheduling/I/O changes against its Git tree."""
    spec = read(DEPLOY)
    sources = source_hashes(path)
    if (spec['snapshot'] != SNAPSHOT or spec['gate'] != GATE_SHA or spec['sources'] != sources
            or sha(WORK/'gate/summary.json') != GATE_SHA):
        raise ValueError('Gate snapshot or deployed sources changed')
    return spec


def release(path, full=False):
    cfg = config(path)
    if not full:
        require_units(path)
        if cache_identity(cfg) != read(CACHE/'identity.json'):
            raise ValueError('Teacher, preprocessing or dataset changed')
        return {**source_hashes(path), **inputs(cfg)}
    spec = deployment(path)
    for split in ('train', 'val'):
        check_verified_cache(split)
    files = [DEPLOY, WORK/'val_probe.json', CACHE/'benchmark.json', CACHE/'verified.json',
             CACHE/'full_train.json', CACHE/'full_val.json', WORK/'gate/summary.json']
    return {**spec['sources'], **inputs(cfg), **{str(f): sha(f) for f in files}}


def build(cfg, ckpt):
    if sha(ckpt) != cfg['v4_ema_sha256']:
        raise ValueError('Wrong V4 checkpoint')
    state = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    if state['epoch'] != 8 or state['config'] != read(cfg['v4_config']):
        raise ValueError('Unexpected V4 config or epoch')
    model = planner_type()(state['config']['energy'])
    model.load_planner(state['ema'])
    return model


def groups(net):
    a, b = [], []
    for name, param in net.named_parameters():
        is_a = name.startswith(('vis_proj.', 'sampler.', 'scorer.global_embed.')) or '.cross.' in name
        (a if is_a else b).append(param)
    if len(b) != 227 - 5*4 - 2 or len(a) != len(list(net.parameters()))-len(b):
        raise ValueError('Unexpected parameter partition')
    return a, b


def rate(step, cfg):
    """V4 rate with zero-based update number, including the final minimum."""
    warm, low = cfg['warmup_steps'], cfg['minimum_lr_ratio']
    if step < warm:
        return (step+1)/warm
    return low + (1.-low)*(1.+math.cos(math.pi*(step-warm)/(STEPS-warm-1)))/2.


def training_forward(ddp, x, y, cfg):
    from directe2e_heads.navsim_v4_planner_head import generation_losses, scorer_loss
    from directe2e_heads.v3_sampling import DeterministicSampling
    with DeterministicSampling():
        pred = ddp(**x)
        raw = generation_losses(pred, y)
        raw['scorer'] = scorer_loss(pred, y, x['ego_status'])
        total = sum(raw[k]*cfg['loss_weights'][k] for k in KEYS)
    return pred, raw, total


def norm(params):
    values = []
    for p in params:
        if p.grad is None:
            raise RuntimeError('Disconnected trainable parameter')
        values.append(p.grad.detach().float().norm())
    return torch.stack(values).norm()


@torch.no_grad()
def blind_probe(net, x):
    net.eval()
    normal = net(**x)
    blind = net(**dict(x, valid_mask=torch.zeros_like(x['valid_mask']),
                       depth_shell=torch.zeros_like(x['depth_shell'])))
    if not (check_outputs(normal) and check_outputs(blind)):
        raise FloatingPointError('Nonfinite blind comparison')
    delta = normal['poses'][..., :2]-blind['poses'][..., :2]
    return dict(max_abs_xy=float(delta.abs().max()), max_l2=float(delta.norm(dim=-1).max()),
                max_score=float((normal['score']-blind['score']).abs().max()))


def gate_decision(rows, peers):
    if [r['step'] for r in rows] != list(range(1, 101)):
        raise ValueError('Expected exactly 100 updates')
    ratios = np.array([r['ratio'] for r in rows[19:]])
    trends = {k: trend(np.array([r['raw/'+k] for r in rows])) for k in KEYS}
    seen = [i for p in peers for i in p['indices']]
    checks = dict(devices=verify_proofs(peers), finite=all(r['finite'] for r in rows),
                  architecture=all(p['modules_checked'] > 0 for p in peers),
                  memory=all(p['peak_gib'] < 85. for p in peers),
                  unique=len(seen) == len(set(seen)) == 3200 and
                  all(p['indices'] == gate_indices()[i::4] for i, p in enumerate(peers)),
                  gradients=bool(((ratios >= .05) & (ratios <= 5.)).all()),
                  blind=all(p['blind']['max_abs_xy'] > .1 for p in peers),
                  deterministic=all(p['sampling']['repeat'] and p['sampling']['grid_grad'] > 0
                                    and p['sampling']['map_grad'] > 0 for p in peers))
    for name in ('sampler_grad', 'attention_grad', 'projection_grad'):
        checks[name] = all(math.isfinite(r[name]) and r[name] > 0 for r in rows)
    checks.update({k+'_stable': t['stable'] for k, t in trends.items()})
    return dict(checks=checks, passed=all(checks.values()), steps=100, devices=peers, trends=trends,
                ratio_min=float(ratios.min()), ratio_median=float(np.median(ratios)),
                ratio_max=float(ratios.max()), unique_frames=len(set(seen)),
                bad_steps=[i for i, r in enumerate(ratios, 20) if not .05 <= r <= 5.])


def require_gate(path):
    gate = WORK/'gate'
    summary = read(gate/'summary.json')
    rows = [json.loads(r) for r in (gate/'iterations.jsonl').read_text().splitlines()]
    peers = [read(gate/f'rank_{i}.json') for i in range(4)]
    decision = gate_decision(rows, peers)
    spec = deployment(path)
    cfg = config(path)
    original = read(WORK/'units.json')
    baseline = original['sources']
    changed = {k for k, v in spec['sources'].items() if baseline.get(k) != v}
    allowed = {'env/e2e/'+s for s in ('build_v5b_cache.py', 'v5b_train.py', 'v5b_val.py',
                                      'v5b_navtest.py', 'v5b_run.sh', 'v5b_accept.sh')}
    identity = read(CACHE/'identity.json')
    if (changed - allowed or sorted(changed) != spec['changed'] or set(baseline) != set(spec['sources'])
            or not original['passed'] or original['tests'] != 23 or not original['pytorch']['selection_verified']
            or identity['code'] != baseline['env/e2e/build_v5b_cache.py']
            or cache_identity(cfg) != dict(identity, code=spec['sources']['env/e2e/build_v5b_cache.py'])):
        raise RuntimeError('Unapproved source, input or preprocessing drift')
    if (not decision['passed'] or any(summary[k] != v for k, v in decision.items())
            or summary['release'] != read(gate/'release.json')
            or summary['release'] != {**baseline, **inputs(cfg)}
            or summary['log_sha256'] != sha(gate/'iterations.jsonl')
            or summary['test_sha256'] != sha('env/e2e/test_v5b.py')):
        raise RuntimeError('Missing, failed or stale V5-B gate')


def sampling_probe(device):
    """Repeat the V4 deterministic forward/adjoint on a nontrivial subpixel grid."""
    from directe2e_heads.v3_sampling import DeterministicSampling
    from torch.nn.functional import grid_sample
    x = torch.arange(2*3*16*28, device=device, dtype=torch.float32).reshape(2, 3, 16, 28)/100.
    grid = torch.linspace(-1.05, 1.05, 512, device=device).reshape(2, 64, 2, 2)

    def trial(x, grid):
        x, grid = x.requires_grad_(), grid.requires_grad_()
        with DeterministicSampling():
            sampled = grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
            loss = sampled.square().mean()
        return (sampled.detach(), *torch.autograd.grad(loss, (x, grid)))

    first = trial(x, grid)
    repeat = all(torch.equal(a, b) for a, b in zip(first, trial(x, grid)))
    ref = trial(x.detach().cpu(), grid.detach().cpu())
    errors = []
    for value, expected in zip(first, ref):
        torch.testing.assert_close(value.cpu(), expected, rtol=1e-4, atol=1e-4)
        errors.append(float((value.cpu()-expected).abs().max()))
    if not repeat or not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('Nondeterministic PPU sampling')
    return dict(repeat=repeat, grid_grad=float(first[2].norm()), map_grad=float(first[1].norm()),
                max_errors=errors)


def resume_epoch(out, cfg, provenance, model, ema, opt, rank):
    """Resume only an atomically committed epoch. Re-run any interrupted next epoch."""
    from env.e2e.v5b_val import restore_curve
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
        if not probe:
            require_gate(path)
        current = release(path, full=not probe)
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
    cross = [p for n, p in net.named_parameters() if '.cross.' in n]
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
    data = PackedDataset(cfg, 'train', probe)
    indices = list(range(rank, 3200, 4)) if probe else epoch_indices(first)[rank::4]
    # Worker creation must not advance the planner's dropout RNG on resume.
    options = dict(batch_size=8, num_workers=cfg['workers'] if probe else 8,
                   pin_memory=True, persistent_workers=True,
                   generator=torch.Generator().manual_seed(0))
    loader = DataLoader(data, sampler=indices, **options)
    if len(loader) != (100 if probe else 2660):
        raise ValueError('Wrong number of updates')
    if not probe:
        from env.e2e.v5b_val import validate, val_batch
        val = PackedDataset(cfg, 'val')
        val_loader = DataLoader(val, sampler=range(rank, len(val), 4),
                                **dict(options, num_workers=6, batch_size=val_batch(), prefetch_factor=1))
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
            proof['blind'] = blind_probe(net, x)
            proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
            save(out/f'rank_{rank}.json', proof)
            dist.barrier()
            if rank == 0:
                stream.close()
                if provenance != release(path):
                    raise RuntimeError('Source or inputs changed during gate')
                summary = gate_decision(rows, [read(out/f'rank_{i}.json') for i in range(4)])
                summary.update(release=provenance, log_sha256=sha(out/'iterations.jsonl'),
                               test_sha256=sha('env/e2e/test_v5b.py'))
                save(out/'summary.json', summary)
                for k, value in proof['blind'].items():
                    monitor.writer.add_scalar('blind/'+k, value, step)
                print(json.dumps(summary['checks']), flush=True)
            dist.barrier()
            break
        if validate(net, ema, opt, val_loader, device, cfg, out, epoch, step, monitor.writer):
            break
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

