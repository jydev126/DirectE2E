"""Resolve the small V4-A overlay against the original, hash-bound V4 configuration."""
from pathlib import Path

import numpy as np
import torch

from env.e2e.v3_data import read, sha
from mmdet3d.models.navsim_planner_v4a import NavsimPlannerV4A

CONFIG = Path('configs/e2e/navsim_v4a.json')
WORK = Path('work_dirs/e2e/navsim_v4a')
V4 = Path('work_dirs/e2e/navsim_v4_kinematic/gate_b')
AUTO = WORK/'auto'
MODES = {'frozen': 'frozen', 'stage4_detach_depth': 'stage4'}
OVERLAYS = {mode: CONFIG.with_name(f'navsim_v4a_{suffix}.json') for mode, suffix in MODES.items()}


def config(mode='frozen'):
    spec = read(CONFIG)
    cfg = read(spec['base'])
    release = read(V4 / 'release.json')
    if (sha(spec['base']) != release['config_sha256'] or sha(cfg['control_anchors']) != release['anchor_sha256']
            or sha(Path(cfg['road_cache'])/'manifest.json') != release['road_manifest']
            or Path(spec['work_dir']) != WORK or spec['backbone_lr_multiplier'] != .1
            or spec['in_channels'] != [96, 192, 384, 768] or spec['front_hw'] != [512, 1408]
            or spec['rgb_mean'] != [.485, .456, .406] or spec['rgb_std'] != [.229, .224, .225]):
        raise ValueError('V4-A control contract changed')
    lr = cfg['lr']*spec['backbone_lr_multiplier']
    if mode != 'trainable':
        overlay = read(OVERLAYS[mode])
        suffix = MODES[mode]
        if (overlay['base'] != str(CONFIG) or overlay['backbone_mode'] != mode
                or overlay['work_dir'] != f'{WORK}_{suffix}'
                or overlay['eval_dir'] != f'eval_results/e2e/navsim_v4a_{suffix}'
                or overlay['backbone_lr'] != (0. if mode == 'frozen' else 5e-6)):
            raise ValueError('Inconsistent backbone overlay')
        lr = overlay['backbone_lr']
        spec.update(work_dir=overlay['work_dir'], eval_dir=overlay['eval_dir'],
                    backbone_lr_multiplier=lr/cfg['lr'])
    spec['backbone_mode'] = mode
    cfg.update(v4a=spec, work_dir=spec['work_dir'], eval_dir=spec['eval_dir'],
               backbone_lr=lr, backbone_mode=mode)
    return cfg


def sources():
    original = read(V4/'release.json')['source_sha256']
    drift = [k for k, v in original.items() if sha(k) != v]
    if drift:
        raise ValueError(f'V4 drift: {drift}')
    files = [CONFIG, *OVERLAYS.values(), V4/'release.json', Path('mmdet3d/models/navsim_planner_v4a.py'),
             Path('mmdet3d/models/necks/fpn.py'), Path('mmdet3d/models/fbbev/modules/depth_net.py'),
             Path('env/e2e/v4a_runtime.py'), Path('env/e2e/v4a_data.py'), Path('env/e2e/test_v4a.py')]
    return {**original, **{str(p): sha(p) for p in files}}


def build(cfg):
    with np.load(cfg['control_anchors']) as a:
        return NavsimPlannerV4A(cfg, torch.from_numpy(a['anchors']))


def optimizer(model, cfg):
    base, backbone = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith('img_backbone.') else base).append(p)
    if set(backbone) != {p for p in model.img_backbone.parameters() if p.requires_grad}:
        raise RuntimeError('Invalid optimizer grouping')
    groups = [dict(params=base, lr=cfg['lr'])]
    if backbone:
        groups.append(dict(params=backbone, lr=cfg['backbone_lr']))
    return torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
