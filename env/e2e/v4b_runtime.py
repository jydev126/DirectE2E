"""V4-B runtime helpers for RTX 5090 (CUDA + NCCL + optional BF16 autocast)."""
from __future__ import annotations

import os
from pathlib import Path
import random
import numpy as np
import torch

from env.e2e.v3_data import read, sha
from env.e2e.v3_runtime import move, DeterministicSampling
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import generation_losses
from mmdet3d.models.fbbev.planner_head.navsim_v4b_road_margin import (
    NavsimPlannerV4B,
    V4BPlannerHead,
    scorer_loss_v4b,
)


def setup_5090(deterministic: bool = True, tf32: bool = True, seed: int = 0):
    """Initialize CUDA device and determinism for RTX 5090 (no PPU card restrictions)."""
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.empty(1, device=device)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True

    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)

    prop = torch.cuda.get_device_properties(local_rank)
    proof = dict(
        rank=int(os.environ.get('RANK', '0')),
        local_rank=local_rank,
        world_size=int(os.environ.get('WORLD_SIZE', '1')),
        name=prop.name,
        capability=list(torch.cuda.get_device_capability(local_rank)),
        total_memory_mib=round(prop.total_memory / (1024 ** 2), 1),
        uuid='gpu-' + str(prop.uuid).lower(),
        tf32=bool(tf32),
        deterministic=bool(deterministic),
    )
    return device, proof


def build_v4b(cfg: dict, nuimages: Path | str | None = None) -> NavsimPlannerV4B:
    """Build NavsimPlannerV4B with V4BPlannerHead."""
    assert cfg['planner'] == 'V4B' and not cfg['use_aux_heads'] and cfg['detach_history']
    assert cfg['model']['depth_net']['loss_depth_weight'] == cfg['loss_weights']['depth'] == 0.5
    path = Path(cfg['control_anchors'])
    assert sha(path) == read(path.parent / 'fit.json')['sha256']
    with np.load(path) as f:
        controls = torch.from_numpy(f['anchors'])

    model = NavsimPlannerV4B(cfg['visual_config'], torch.zeros_like(controls), auxiliary=False)
    model.planner_head = V4BPlannerHead(
        model.planner_head,
        controls,
        cfg['energy'],
        use_truncated_diffusion=cfg.get('use_truncated_diffusion', False),
        road_head_type=cfg.get('road_head_type', 'step_margin'),
        use_cf_road=cfg.get('use_cf_road', True),
        road_cliff=cfg.get('road_cliff'),
        cf_cfg=cfg.get('cf_cfg'),
    )
    if nuimages is not None:
        model.load_nuimages(str(nuimages))
    return model


def training_forward_v4b(net, model, features, labels, cfg):
    """Run V4-B training forward with optional BF16 autocast and strict FP32 physics/losses."""
    use_amp = bool(cfg.get('amp', False))
    amp_dtype = torch.bfloat16 if cfg.get('amp_dtype', 'bf16') == 'bf16' else torch.float16
    fwd_features = dict(features)
    fwd_features['gt_target'] = labels['target']

    with DeterministicSampling():
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            out = net(fwd_features, return_details=True)

        # Force FP32 for all physics / SDF queries / loss calculations
        with torch.amp.autocast('cuda', enabled=False):
            depth = model.compute_depth_loss(labels['gt_depth'], out['depth'].float()) / model.depth_net.loss_depth_weight
            gen = generation_losses(out, labels)
            sc_total, sc_parts, sc_metrics = scorer_loss_v4b(
                out, labels, features['ego_status'], road_cfg=cfg.get('road_margin_cfg'),
            )
            raw = dict(depth=depth, **gen, scorer=sc_total)
            weighted = {k: v * cfg['loss_weights'][k] for k, v in raw.items()}

    return out, raw, weighted, sc_parts, sc_metrics
