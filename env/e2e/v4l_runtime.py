"""V4-L runtime: model construction, optimizer groups, and BF16-visual/FP32-head training forward."""
import json
from pathlib import Path

import os
import sys

if Path(sys.prefix).name == '.venv-5090':
    root = Path(sys.prefix).parent
    v = root / 'work_dirs/cuda5090/v4'
    nav = root / 'work_dirs/navsim_runtime'
    os.environ.setdefault('NAVSIM_DEVKIT_ROOT', str(nav / 'navsim'))
    os.environ.setdefault('OPENSCENE_DATA_ROOT', '/dataset/yjy/navsim')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    paths = [v / 'native', v / 'devkit', v / 'packages', root, os.environ['NAVSIM_DEVKIT_ROOT'], nav / 'nuplan']
    sys.path[:0] = list(map(str, paths))
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, paths))

import numpy as np
import torch

from mmdet3d.models.navsim_planner_v4l import NavsimPlannerV4L


def load_config(path='configs/e2e/navsim_v4l.json'):
    return json.loads(Path(path).read_text())


def build_model(cfg, load_pretrained=True):
    with np.load(cfg['control_anchors']) as archive:
        controls = torch.from_numpy(archive['anchors']).float()
    model = NavsimPlannerV4L(cfg, controls)
    ckpt = cfg['v4l'].get('nuimages_ckpt')
    if load_pretrained:
        model.load_nuimages(ckpt)
    return model


def build_optimizer(model, cfg):
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('img_backbone.')]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')]
    groups = []
    if backbone_params:
        groups.append({'params': backbone_params, 'lr': float(cfg['backbone_lr'])})
    groups.append({'params': other_params, 'lr': float(cfg['lr'])})
    return torch.optim.AdamW(groups, weight_decay=float(cfg['weight_decay']))


def training_forward_v4l(model, batch, labels, weights, amp_bf16=True):
    """Run V4-L forward with visual BF16 autocast and FP32 planner/scorer/losses."""
    device_type = 'cuda' if next(model.parameters()).is_cuda else 'cpu'
    use_amp = bool(amp_bf16 and device_type == 'cuda')
    raw = model.module if hasattr(model, 'module') else model

    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling
    from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import generation_losses, scorer_loss

    with DeterministicSampling():
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
            output = model(batch, return_details=True)
        depth = raw.compute_depth_loss(labels['gt_depth_front'], labels['gt_depth_other'],
                                       tuple(x.float() for x in output['depth']))
        losses = generation_losses(output, labels)
        losses['scorer'] = scorer_loss(output, labels, batch['ego_status'])
        losses['depth'] = depth / raw.depth_net.loss_depth_weight
        total = sum(float(weights[k]) * losses[k] for k in weights)
    return total, losses, output
