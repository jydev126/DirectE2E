"""V5-D, 100 isolated DDP updates followed by a fresh 12-epoch EMA run."""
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

from env.e2e.build_v5d_cache import cache_identity, frame_path, load_frame
from env.e2e.v3_data import manifest
from env.e2e.v4_data import V4Dataset
from env.e2e.v4_gate import trend
from env.e2e.v5b_train import KEYS, norm, rate, sampling_probe, training_forward
from env.e2e.v5c_train import make_optimizer, parameter_digest, resume_epoch
from env.e2e.v5c_val import validate
from env.e2e.v5d_common import (CACHE, SPLITS, WORK, build, check_outputs, config, epoch_indices,
                                gate_indices, move, read, require_units, save, setup, sha, sources,
                                verify_device_nodes, verify_proofs)
from env.navsim.training_monitor import TrainingMonitor


class PackedDataset(Dataset):
    def __init__(self, cfg, split, gate=False):
        self.split = split
        self.dataset = V4Dataset(read(cfg['v4_config']), split)
        prefix = 'gate' if gate else 'full'
        info = read(CACHE/f'{prefix}_{split}.json')
        self.records = info['records']
        ids = gate_indices() if gate else range(SPLITS[split])
        if info['binding'] != sha(CACHE/'identity.json') or len(self.records) != len(ids):
            raise ValueError('Stale cache manifest')
        for i, row in zip(ids, self.records, strict=True):
            if row['index'] != i or row['token'] != self.dataset.tokens[i]:
                raise ValueError('Token order mismatch')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        row = self.records[i]
        token, history, target = self.dataset.record(row['index'])
        if token != row['token']:
            raise ValueError('SQLite/cache index drift')
        x = load_frame(self.split, row)
        frame = history[-1]
        x.update(ego_status=np.asarray(frame['ego_dynamic_state'], np.float32),
                 command=np.asarray(frame['driving_command'], np.float32))
        if self.split == 'val':
            return x, i
        return x, self.dataset.labels(row['index'], torch.from_numpy(target))


def release(full=False):
    cfg = config()
    require_units()
    v4 = read(cfg['v4_config'])
    audit = read(WORK/'coverage.json')
    if (not audit['passed'] or audit['source'] != sha(CACHE/'gate_train.json')
            or audit['summary']['n'] != 3200 or read(CACHE/'identity.json') != cache_identity(cfg)):
        raise ValueError('Gate coverage or dataset identity changed')
    files = [WORK/'units.json', WORK/'coverage.json', CACHE/'identity.json', CACHE/'gate_train.json',
             Path(cfg['control_anchors']), Path(v4['cache'])/'identity.json', Path(v4['cache'])/'sample_weight.npy',
             Path(v4['road_cache'])/'manifest.json', Path(v4['metric_index']),
             Path('work_dirs/navsim/v2a/physical_device_guard.json')]
    if full:
        files.extend([CACHE/'full_train.json', CACHE/'full_val.json', WORK/'gate/summary.json'])
    return {**sources(), **{str(p): sha(p) for p in files}}


def verify_full(cfg):
    """Check all file lengths now and SHA256 on every training and validation read."""
    seen = set()
    for split, n in SPLITS.items():
        records = read(CACHE/f'full_{split}.json')['records']
        rows = manifest(cfg['manifests'], split)
        if len(records) != n:
            raise ValueError('Incomplete cache')
        if split == 'train' and any(records[r['index']] != r for r in read(CACHE/'gate_train.json')['records']):
            raise ValueError('Gate records changed')
        for i, r in enumerate(records):
            token = r['token']
            if token in seen or r['index'] != i or token != rows[i]['token']:
                raise ValueError('Duplicate or mismatched token')
            seen.add(token)
            path = frame_path(split, token)
            if path.is_symlink() or path.stat().st_size != r['bytes']:
                raise ValueError(f'Bad file: {path}')
    if len(seen) != 103288:
        raise ValueError('Incomplete full cache')


def require_gate():
    gate = WORK/'gate'
    summary = read(gate/'summary.json')
    rows = [json.loads(r) for r in (gate/'iterations.jsonl').read_text().splitlines()]
    peers = [read(gate/f'rank_{i}.json') for i in range(4)]
    decision = gate_decision(rows, peers)
    if (not decision['passed'] or (WORK/'gate.exit').read_text().strip() != '0'
            or any(summary[k] != v for k, v in decision.items())
            or summary['release'] != read(gate/'release.json') or summary['release'] != release()
            or summary['log_sha256'] != sha(gate/'iterations.jsonl')):
        raise RuntimeError('Missing, stale or failed DDP gate')


def gate_decision(rows, peers):
    if [r['step'] for r in rows] != list(range(1, 101)):
        raise ValueError('Expected exactly 100 updates')
    trends = {k: trend(np.array([r['raw/'+k] for r in rows])) for k in KEYS}
    total = trend(np.array([r['total'] for r in rows]))
    seen = [i for p in peers for i in p['indices']]
    checks = dict(devices=verify_proofs(peers),
                  finite=all(r['finite'] and all(math.isfinite(x) for x in r.values()) for r in rows),
                  scratch=len({p['initial_sha256'] for p in peers}) == 1,
                  memory=all(p['reserved_gib'] < 85. for p in peers),
                  unique=len(seen) == len(set(seen)) == 3200
                         and all(p['indices'] == gate_indices()[i::4] for i, p in enumerate(peers)),
                  deterministic=all(p['sampling']['repeat'] for p in peers),
                  convergence=total['last20'] < total['first20'] and not total['sustained_divergence'],
                  gradients=all(p['gradients_passed'] for p in peers))
    for kind in ('black', 'zero_depth'):
        checks[kind] = all(p['blind'][kind+'_max_m'] > .1 for p in peers)
    return dict(checks=checks, passed=all(checks.values()), steps=len(rows), devices=peers,
                trends=trends, total=total, unique_frames=len(set(seen)))


@torch.no_grad()
def blind_probe(net, x, indices):
    net.eval()
    normal = net(**x)
    results = {}
    records = []
    for idx in indices:
        with np.load(CACHE/f'black_{idx}.npz', allow_pickle=False) as f:
            records.append(dict(f))
    black = move(torch.utils.data.default_collate(records), x['K'].device)
    if not all(torch.equal(black[k], x[k]) for k in ('K', 'ego2cam')):
        raise RuntimeError('Black RGB rig identity mismatch')
    for kind, replace in [('black', black), ('zero_depth', dict(depth_shell=torch.zeros_like(x['depth_shell'])))]:
        pred = net(**dict(x, **replace))
        if not (check_outputs(pred) and check_outputs(normal)):
            raise FloatingPointError('Non-finite blind probe')
        delta = (pred['poses']-normal['poses'])[..., :2].norm(dim=-1)
        results[kind+'_max_m'] = float(delta.max())
        results[kind+'_selected_changed'] = int((pred['selected'] != normal['selected']).sum())
    return results


def grad_groups(net):
    # Every leaf with parameters must participate after the zero readouts and AdaLN have opened.
    return {name: list(m.parameters(recurse=False)) for name, m in net.named_modules()
            if any(True for _ in m.parameters(recurse=False))}


@torch.no_grad()
def measure_validation(ema, loader, device):
    from env.e2e.v5b_val import pack_candidates
    ema.eval()
    for i, (x, _) in enumerate(loader):
        if i == 2:
            torch.cuda.synchronize(device)
            start = time.monotonic()
        pack_candidates(ema(**move(x, device)))
        if i == 11:
            torch.cuda.synchronize(device)
            return (time.monotonic()-start)/10.
    raise RuntimeError('Short validation timing probe')


def train(stage, resume=False):
    cfg = config()
    probe = stage == 'gate'
    if resume and probe:
        raise ValueError('The gate must start from scratch')
    out = WORK/stage
    out.mkdir(exist_ok=True, parents=True)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('nccl', timeout=timedelta(hours=3))
    if rank == 0:
        if not probe:
            require_gate()
            verify_full(cfg)
        current = release(full=not probe)
        if resume:
            if current != read(out/'release.json'):
                raise ValueError('Resume source drift')
        else:
            if (out/'iterations.jsonl').exists() or (out/'last.ckpt').exists():
                raise FileExistsError('Existing run, refusing to overwrite')
            save(out/'release.json', current)
    dist.barrier()
    provenance = read(out/'release.json')
    torch.manual_seed(cfg['seed'])
    net = build(cfg)
    initial = parameter_digest(net)
    if not probe and initial != read(WORK/'gate/summary.json')['devices'][rank]['initial_sha256']:
        raise RuntimeError('Scratch initialization differs from the gate')
    net.to(device)
    names = {k: type(m).__name__ for k, m in net.named_modules()}
    proof.update(modules_checked=len(names), sampling=sampling_probe(device), indices=[])
    groups = grad_groups(net)
    peak_grads = torch.zeros(len(groups), device=device)
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = make_optimizer(net, cfg)
    proof.update(initialization=cfg['initialization'], initial_sha256=initial, anchors_sha256=cfg['anchors_sha256'],
                 optimizer_groups=len(opt.param_groups), base_lr=opt.param_groups[0]['lr'],
                 trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    first = resume_epoch(out, cfg, provenance, net, ema, opt, rank) if resume else 0
    step = first*2660
    if rank == 0:
        stream = (out/'iterations.jsonl').open('a' if resume else 'x', buffering=1)
        save(out/'modules.json', names)
        print('scratch', initial, 'AdamW base lr', proof['base_lr'], 'start step', step, flush=True)
    save(out/f'rank_{rank}.json', proof)
    monitor = TrainingMonitor(out, device, rank, 4)
    data = PackedDataset(cfg, 'train', probe)
    indices = (list(range(3200)) if probe else epoch_indices(first))[rank::4]
    # Worker creation must not advance the planner's dropout RNG on resume.
    options = dict(batch_size=8, num_workers=cfg['workers'],
                   pin_memory=True, persistent_workers=True, prefetch_factor=1,
                   generator=torch.Generator().manual_seed(0))
    loader = DataLoader(data, sampler=indices, **options)
    if len(loader) != (100 if probe else 2660):
        raise ValueError('Wrong number of updates')
    if not probe:
        val = PackedDataset(cfg, 'val')
        val_loader = DataLoader(val, sampler=range(rank, len(val), 4),
                                **dict(options, num_workers=cfg['val_workers'], batch_size=cfg['val_batch'], prefetch_factor=1))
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
            opt.param_groups[0]['lr'] = cfg['lr']*factor
            opt.zero_grad(set_to_none=True)
            pred, raw, loss = training_forward(ddp, x, y, cfg)
            values = torch.stack([loss.detach(), *[raw[k].detach() for k in KEYS]])
            dist.all_reduce(values)
            values /= 4
            monitor.check_finite(values, step, epoch)
            loss.backward()
            if probe:
                values_by_leaf = torch.stack([norm(params) for params in groups.values()])
                peak_grads = torch.maximum(peak_grads, values_by_leaf)
            gradients = {k+'_grad': norm(m.parameters()) for k, m in (
                ('encoder', net.encoder), ('probe', net.probe), ('planner', net.planner),
                ('scorer', net.scorer), ('controls', net.planner.control), ('score_global', net.scorer.reader))}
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
            health = torch.stack([(~valid).float(), norms.new_tensor(peak)])
            dist.all_reduce(health, op=dist.ReduceOp.MAX)
            if health[0] or health[1] >= cfg['peak_gib']:
                monitor.stop('output_gradient_or_memory', step, epoch, details={'health': health.tolist()})
            if rank == 0:
                fields = dict(zip(['total', *['raw/'+k for k in KEYS]], values.tolist()))
                fields.update(zip(gradients, norms.tolist()))
                fields.update(lr=opt.param_groups[0]['lr'], peak_gib=float(health[1]))
                row = dict(step=step, epoch=epoch, finite=True, unix=time.time(), seconds=time.monotonic()-start, **fields)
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
            proof['gradient_peaks'] = dict(zip(groups, peak_grads.tolist()))
            proof['gradients_passed'] = bool((peak_grads > 0).all())
            proof['blind'] = blind_probe(net, x, proof['indices'][-8:])
            proof['validation_batch_s'] = measure_validation(ema, loader, device)
            proof['reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
            proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
            save(out/f'rank_{rank}.json', proof)
            dist.barrier()
            if rank == 0:
                stream.close()
                if provenance != release():
                    raise RuntimeError('Source or inputs changed during gate')
                summary = gate_decision(rows, [read(out/f'rank_{i}.json') for i in range(4)])
                summary.update(release=provenance, log_sha256=sha(out/'iterations.jsonl'),
                               test_sha256=sha('env/e2e/test_v5d.py'))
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
    parser.add_argument('stage', choices=['gate', 'train'])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    train(args.stage, args.resume)
