"""Guarded V3-A model construction and shared FP32 loss interface."""
import os
import random
from pathlib import Path

import numpy as np
import torch
from env.navsim.device_guard import initialize_guard, verify_device_nodes
from env.e2e.v3_data import read
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.planner_head.navsim_v3_planner_head import V3PlannerHead
from mmdet3d.models.fbbev.planner_head.physical_potential_losses import generation_losses, scorer_loss
from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling


def setup():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise RuntimeError('Physical device mask mismatch')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    proof = initialize_guard()
    rank = int(os.environ.get('LOCAL_RANK', 0))
    expected = read('work_dirs/navsim/v2a/physical_device_guard.json')['per_rank'][rank]
    uuid = str(torch.cuda.get_device_properties(rank).uuid)
    if expected['logical'] != rank or expected['physical'] != rank + 4 or uuid != expected['uuid']:
        raise RuntimeError('Physical device UUID mismatch')
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    return device, dict(**proof, uuid=uuid, physical=rank+4, nodes=verify_device_nodes(), pid=os.getpid())


def build(cfg, nuimages):
    if (cfg['use_aux_heads'] or cfg['amp'] or cfg['seed'] != 0 or not cfg['deterministic']
            or cfg['planner'] != 'V3-A' or cfg['epochs'] != 12 or cfg['global_batch_size'] != 32
            or cfg['per_device_batch_size'] != 8 or cfg['model']['depth_net']['loss_depth_weight'] != .5
            or cfg['loss_weights']['depth'] != .5):
        raise ValueError('V3-A training contract mismatch')
    anchors = torch.from_numpy(np.load(Path(cfg['cache']) / 'navtrain_anchors_64_disp.npy'))
    model = NavsimPlannerV2A(cfg['visual_config'], anchors, auxiliary=False)
    model.planner_head = V3PlannerHead(model.planner_head, cfg['energy'], cfg['use_truncated_diffusion'])
    model.load_nuimages(nuimages)
    return model


def move(batch, device):
    return [{k: v.to(device, non_blocking=True) for k, v in d.items()} for d in batch]


def training_forward(net, model, features, labels, cfg):
    with DeterministicSampling():
        out = net(features, return_details=True)
        # Repository implementation already multiplies the depth BCE by its weight.
        raw = dict(depth=model.compute_depth_loss(labels['gt_depth'], out['depth']) / cfg['loss_weights']['depth'])
        raw.update(generation_losses(out['layers'], labels, features['ego_status']))
        raw['scorer'] = scorer_loss(out, labels, features['ego_status'])
        weighted = {k: v * cfg['loss_weights'][k] for k, v in raw.items()}
    return out, raw, weighted
