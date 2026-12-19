"""NAVSIM V4.1 GT training entry. Shared helpers remain importable."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('d', 'train')
    raise SystemExit(0)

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
             Path(cfg['control_anchors']), Path(v4['cache'])/'release.json', Path(v4['cache'])/'sample_weight.npy',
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
