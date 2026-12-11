"""Stage 2/3 canonical data, frozen loading, provenance and exact lookup helpers."""
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from env.e2e.listwise_cache import METRICS, binding, chunks, digest, load_shard, manifest, read
from mmdet3d.models.fbbev.planner_head.navsim_listwise_scorer import SUBSCORES


def load_config(path):
    config = read(path)
    fixed = dict(subscore_order=list(SUBSCORES), scorer_parameters=3665958,
                 ddc_weight=0., imitation_score_weight=.01, residual=False,
                 tau_gt=.1, tau_s=.1, sigma_m=.5, loss_weights=[1., 1., 1.],
                 amp=False, allow_tf32=True, deterministic_algorithms=True,
                 global_batch=32, per_gpu_batch=8, physical_gpus=[4, 5, 6, 7])
    if any(config[k] != v for k, v in fixed.items()):
        raise ValueError('Locked Stage 2 design changed')
    return config


def setup_device(seed=0):
    from env.navsim.device_guard import initialize_guard
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    proof = initialize_guard()
    local = int(os.getenv('LOCAL_RANK', '0'))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device('cuda', local), proof


def load_generator(ident, device):
    from env.navsim.visual_config import validate_visual_checkpoint
    from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
    ck = torch.load(ident['checkpoint'], map_location='cpu', weights_only=True)
    validate_visual_checkpoint(ck)
    if ck['config'] != read(ident['config']):
        raise ValueError('Frozen visual config drift')
    generator = NavsimPlannerV2A(ident['config'], ck['ema']['planner_head.anchors_64_disp'],
                                auxiliary=False, scoring_mode='expected_pdms', num_quality=6)
    generator.load_state_dict(ck['ema'], strict=True)
    return generator.requires_grad_(False).eval().to(device)


class CanonicalDataset(Dataset):
    """Validate immutable shards once, then use exact cached poses and official labels."""
    def __init__(self, config, split, verify_sources=True, load_images=True):
        if split not in ('train', 'val'):
            raise ValueError('Training/validation entry prohibits navtest')
        root = Path(config['stage1_root'])
        path = root / 'manifests_v3' / f'{split}_manifest.json'
        if digest(path) != config[f'{split}_manifest_sha256']:
            raise ValueError('Manifest digest drift')
        self.manifest = manifest(path, verify_sources=verify_sources)
        if self.manifest['split'] != split or self.manifest['identity_sha256'] != config['stage1_identity']:
            raise ValueError('Split/identity drift')
        self.records = self.manifest['records']
        arrays = []
        for sid, records in enumerate(chunks(self.records, self.manifest['shard_size'])):
            raw = root / 'raw' / split / f'shard_{sid:05d}.npz'
            raw_meta = read(raw.with_suffix('.json'))
            raw_sha = digest(raw)
            if raw_meta['binding'] != binding(path) or raw_meta['sha256'] != raw_sha:
                raise ValueError(f'Raw candidate identity drift: {raw}')
            scored_binding = dict(binding(path), raw_sha256=raw_sha)
            payload = load_shard(root / 'all64' / split / f'shard_{sid:05d}.npz', scored_binding,
                                 [r['token'] for r in records], scored=True)
            if payload is None:
                raise ValueError(f'Missing committed {split} shard {sid}')
            arrays.append(payload)
        keys = ('poses64', 'metrics', 'ade', 'selected', 'native_score', 'ego_status', 'command', 'target')
        self.arrays = {k: np.concatenate([a[k] for a in arrays]) for k in keys}
        self.tokens = [r['token'] for r in self.records]
        self.images = None
        if load_images:
            from env.navsim.data import NavtrainDataset
            ident = self.manifest['identity']
            self.images = NavtrainDataset(ident['index'], ident['data_root'], split)
            if len(self.images) != len(self.records):
                raise ValueError('Image index coverage differs from canonical cache')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        token, history, target = self.images.record(record['index'])
        if token != record['token'] or not np.array_equal(target, self.arrays['target'][index]):
            raise ValueError('Canonical/input token or target mismatch')
        features, _ = self.images.sample(token, history, target)
        for k in ('ego_status', 'command'):
            if not np.array_equal(features[k].numpy(), self.arrays[k][index]):
                raise ValueError(f'Input/cache {k} drift')
        return features, {k: torch.from_numpy(self.arrays[k][index]) for k in ('poses64', 'metrics', 'ade')}, index


def to_device(batch, device):
    features, labels, indices = batch
    return ({k: v.to(device, non_blocking=True) for k, v in features.items()},
            {k: v.to(device, non_blocking=True) for k, v in labels.items()}, indices)


def online_poses(output):
    layer = output['layers'][-1]
    heading = layer['heading']
    return torch.cat((layer['traj'], torch.atan2(heading[..., 0], heading[..., 1])[..., None]), -1)


def alignment(online, canonical):
    xy = (online[..., :2] - canonical[..., :2]).abs().double().flatten()
    angle = online[..., 2] - canonical[..., 2]
    yaw = torch.atan2(angle.sin(), angle.cos()).abs().double().flatten()
    result = dict(max_xy_m=xy.max().item(), p99_xy_m=torch.quantile(xy, .99).item(),
                  mean_yaw_rad=yaw.mean().item(), p99_yaw_rad=torch.quantile(yaw, .99).item(),
                  max_yaw_rad=yaw.max().item())
    result['passed'] = result['max_xy_m'] < .005 and result['p99_xy_m'] < .001 and result['max_yaw_rad'] < .005
    return result


def alternate_native_score(output):
    # Exactly the existing expected_pdms formula, removing DDC and changing IMI
    # 0.01 -> 0.03; retain its epsilon and 0.2 corridor. Legacy head order stays local.
    q, log_im = output['z_safe'].sigmoid(), output['z_im'].log_softmax(-1)
    return (q[..., 0] + 1e-6).log() + (q[..., 1] + 1e-6).log() + (
        (5 * q[..., 3] + 5 * q[..., 2] + 2 * q[..., 4]) / 12 + 1e-6).log() + .03 * log_im + .2 * (log_im + 4).clamp(max=0)


def summarize_selection(metrics, selected):
    selected = np.asarray(selected)
    if selected.shape != (len(metrics),) or not np.issubdtype(selected.dtype, np.integer) or (selected < 0).any() or (selected >= 64).any():
        raise ValueError('Invalid selection coverage/index')
    chosen = metrics[np.arange(len(metrics)), selected].astype(np.float64)
    return dict(samples=len(chosen), means=dict(zip(METRICS, chosen.mean(0).tolist())),
                std=dict(zip(METRICS, chosen.std(0).tolist())))


def merge_indexed(parts, samples):
    indices = np.concatenate([p['indices'] for p in parts])
    if len(indices) != samples or not np.array_equal(np.sort(indices), np.arange(samples)):
        raise ValueError('Duplicate, missing or out-of-range validation sample')
    order = np.argsort(indices)
    return {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}


def learning_rate(update, config, updates_per_epoch):
    warmup = config['warmup_updates']
    if update < warmup:
        return config['learning_rate'] * (update + 1) / warmup
    total = config['epochs'] * updates_per_epoch
    phase = min(1., (update - warmup) / max(1, total - warmup))
    ratio = config['minimum_lr_ratio']
    return config['learning_rate'] * (ratio + (1 - ratio) * (1 + math.cos(math.pi * phase)) / 2)
