"""P1 overlays the locked V4 recipe without editing any released source."""
from pathlib import Path

import torch

from env.e2e import v4_runtime
from env.e2e.v3_data import read, sha
from mmdet3d.models.fbbev.planner_head.navsim_v4p1 import ProgressPlanner
from mmdet3d.models.fbbev.planner_head.v4p1_losses import progress_loss, safety_imitation_loss

CONFIG = 'configs/e2e/navsim_v4p1.json'
V4 = Path('work_dirs/e2e/navsim_v4_kinematic')


def config(path=CONFIG):
    overrides = read(path)
    base = read(overrides['base'])
    for key in ('work_dir', 'eval_dir'):
        if Path(overrides[key]).resolve() == Path(base[key]).resolve():
            raise ValueError('P1 requires independent output paths')
    return {**base, **overrides}


def identity(cfg, path):
    release = read(V4 / 'gate_b/release.json')
    from env.e2e.v4_1.recipes import GT
    assert sha(Path(cfg['cache'])/'release.json') == GT
    assert sha(cfg['nuimages']) == release['nuimages_sha256']
    assert sha(cfg['control_anchors']) == release['anchor_sha256']
    for split, digest in release['audit']['manifests'].items():
        assert sha(Path(cfg['manifests']) / f'{split}_manifest.json') == digest
    sources = [Path(path), Path('env/tests/test_navsim_v4p1.py'),
               *sorted(Path('env/e2e').glob('v4p1*.py')),
               *sorted(Path('mmdet3d/models/fbbev/planner_head').glob('*v4p1*.py'))]
    return dict(gt_release=GT, sources={str(p): sha(p) for p in sources})


def build(cfg):
    model = v4_runtime.build(cfg, cfg['nuimages'])
    if cfg['freeze_non_scorer']:
        path = Path(cfg['finetune_checkpoint'])
        if sha(path) != read(V4 / 'train/epoch_8.json')['sha256']:
            raise ValueError('expected V4 epoch 8 EMA')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        assert ckpt['epoch'] == 8 and ckpt['ema_updates'] == 21280
        model.load_state_dict(ckpt['ema'], strict=True)
    if cfg['use_progress_head']:
        model.planner_head = ProgressPlanner(model.planner_head, cfg)
    if cfg['freeze_non_scorer']:
        model.requires_grad_(False)
        model.planner_head.scorer.requires_grad_(True)
        train_mode(model, cfg)
    return model


def train_mode(net, cfg):
    if cfg['freeze_non_scorer']:
        # Freeze running stats, history dropout and generator noise as well as weights.
        net.eval()
        model = getattr(net, 'module', net)
        model.planner_head.scorer.train()
    else:
        net.train()


def training_forward(net, model, x, y, cfg):
    if not cfg['use_margin_ranking'] and not cfg['unilateral_label_smooth_eps']:
        pred, raw, weighted = v4_runtime.training_forward(net, model, x, y, cfg)
    else:
        with v4_runtime.DeterministicSampling():
            pred = net(x, return_details=True)
            depth = model.compute_depth_loss(y['gt_depth'], pred['depth']) / cfg['loss_weights']['depth']
            raw = dict(depth=depth, **v4_runtime.generation_losses(pred, y))
            raw['scorer'] = safety_imitation_loss(pred, y, x['ego_status'], cfg)
            weighted = {k: v * cfg['loss_weights'][k] for k, v in raw.items()}
    if cfg['use_progress_head']:
        raw['loss_prog'] = progress_loss(pred, y['target'], cfg['rho'])
        weighted['loss_prog'] = cfg['w_loss_prog'] * raw['loss_prog']
    if cfg['freeze_non_scorer']:
        weighted = {k: v for k, v in weighted.items() if k in ('scorer', 'loss_prog')}
    return pred, raw, weighted
