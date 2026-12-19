"""NAVSIM V4.1 GT training entry. Shared helpers remain importable."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('c', 'train')
    raise SystemExit(0)

import argparse
import copy
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader

from env.e2e.v4_data import V4Dataset
from env.e2e.v4_gate import trend
from env.e2e import v5b_train as base
from env.e2e.v5b_train import KEYS, blind_probe, norm, rate, sampling_probe, training_forward
from env.e2e.v5c_common import (ANCHORS_SHA, CACHE, WORK, audit, cache_binding, check_outputs, config, epoch_indices,
                                 gate_indices, move, planner_type, read, save, setup, sha, source_hashes,
                                 verify_device_nodes, verify_proofs)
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
    if (not units['passed'] or units['sources'] != sources or not units['pytorch']['selection_verified']
            or units['tests'] != len(set(units['names'])) or units['tests'] < 29
            or not {'test_scratch_initialization', 'test_single_optimizer'} <= set(units['names'])):
        raise RuntimeError('Missing, stale or incomplete V5-C CPU tests')
    v4 = read(cfg['v4_config'])
    files = [WORK/'units.json', WORK/'val_probe.json', Path(cfg['control_anchors']),
             Path(v4['cache'])/'release.json', Path(v4['cache'])/'sample_weight.npy',
             Path(v4['road_cache'])/'manifest.json', Path(v4['metric_index']),
             Path('work_dirs/navsim/v2a/physical_device_guard.json')]
    if full:
        files.append(WORK/'gate/summary.json')
    return {**sources, **cache_binding(cfg, coverage=coverage), **{str(f): sha(f) for f in files}}


def require_gate(path, current=None):
    gate = WORK/'gate'
    summary = read(gate/'summary.json')
    rows = [json.loads(r) for r in (gate/'iterations.jsonl').read_text().splitlines()]
    peers = [read(gate/f'rank_{i}.json') for i in range(4)]
    decision = gate_decision(rows, peers)
    if current is None:
        current = release(path, full=True)
    baseline = {k: v for k, v in current.items() if k != str(gate/'summary.json')}
    if (not decision['passed'] or (WORK/'gate.exit').read_text().strip() != '0'
            or current[str(gate/'summary.json')] != sha(gate/'summary.json')
            or any(summary[k] != v for k, v in decision.items())
            or summary['release'] != read(gate/'release.json') or summary['release'] != baseline
            or summary['log_sha256'] != sha(gate/'iterations.jsonl')
            or summary['test_sha256'] != sha('env/e2e/test_v5c.py')):
        raise RuntimeError('Missing, stale or failed V5-C scratch gate')


def gate_decision(rows, peers):
    if [r['step'] for r in rows] != list(range(1, 101)):
        raise ValueError('Expected exactly 100 updates')
    # Individual losses are diagnostic at cold start. Check convergence on the weighted objective.
    trends = {k: trend(np.array([r['raw/'+k] for r in rows])) for k in KEYS}
    total = trend(np.array([r['total'] for r in rows]))
    seen = [i for p in peers for i in p['indices']]
    checks = dict(
        devices=verify_proofs(peers),
        finite=all(r['finite'] and all(math.isfinite(x) for x in r.values()) for r in rows),
        architecture=all(p['modules_checked'] > 0 for p in peers),
        scratch=all(p['initialization'] == 'scratch' and p['anchors_sha256'] == ANCHORS_SHA
                    and p['optimizer_groups'] == 1 and p['base_lr'] == 1e-4 for p in peers)
                and len({p['initial_sha256'] for p in peers}) == 1,
        memory=all(p['peak_gib'] < 85. and p['reserved_gib'] < 85. for p in peers),
        unique=len(seen) == len(set(seen)) == 3200
               and all(p['indices'] == gate_indices()[i::4] for i, p in enumerate(peers)),
        blind=all(math.isfinite(p['blind']['max_l2']) and p['blind']['max_l2'] > .1 for p in peers),
        deterministic=all(p['cudnn_deterministic'] and p['sampling']['repeat'] and p['sampling']['grid_grad'] > 0
                          and p['sampling']['map_grad'] > 0 for p in peers),
        convergence=total['last20'] <= total['first20'] and not total['sustained_divergence'])
    for name in ('encoder_grad', 'sampler_grad', 'attention_grad', 'projection_grad'):
        checks[name] = all(math.isfinite(r[name]) and r[name] > 0 for r in rows)
    return dict(checks=checks, passed=all(checks.values()), steps=len(rows), devices=peers,
                trends=trends, total=total, unique_frames=len(set(seen)))


def planner_attention(net):
    layers = [*net.layers, *net.scorer.blocks]
    params = [p for layer in layers for p in layer.cross.parameters()]
    if len(layers) != 5 or len(params) != 20:
        raise ValueError('Expected five packed QKV and output projections')
    return params


def build(cfg):
    path = Path(cfg['control_anchors'])
    if cfg['initialization'] != 'scratch' or sha(path) != cfg['anchors_sha256']:
        raise ValueError('Expected the original V4 control anchors')
    with np.load(path, allow_pickle=False) as anchors:
        z0 = torch.from_numpy(anchors['z0'])
    return planner_type()(read(cfg['v4_config'])['energy'], z0)


def make_optimizer(net, cfg):
    return torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                             lr=cfg['lr'], weight_decay=cfg['weight_decay'])


def parameter_digest(net):
    digest = hashlib.sha256()
    for name, param in net.named_parameters():
        digest.update(name.encode())
        digest.update(param.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def resume_epoch(out, cfg, provenance, model, ema, opt, rank):
    """Resume only an atomically committed epoch. Re-run any interrupted next epoch."""
    from env.e2e.v5c_val import restore_curve
    state = torch.load(out/'last.ckpt', map_location='cpu', weights_only=False)
    if (state['release'] != provenance or state['config'] != cfg or state['step'] != state['epoch']*2660
            or len(state['optimizer']['param_groups']) != 1
            or not all(torch.equal(state[k]['z0'], model.z0.cpu()) for k in ('raw', 'ema'))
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
