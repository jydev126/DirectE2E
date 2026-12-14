"""V4 visual model and six unweighted losses, scoped to deterministic sampling."""
from pathlib import Path
import numpy as np
import torch

from env.e2e.v3_runtime import setup, move, DeterministicSampling
from env.e2e.v3_data import read, sha
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import V4PlannerHead, generation_losses, scorer_loss


def build(cfg,nuimages):
    assert cfg['planner']=='V4' and not cfg['use_aux_heads'] and cfg['detach_history']
    assert cfg['seed']==0 and not cfg['amp'] and cfg['deterministic'] and cfg['epochs']==12
    assert cfg['model']['depth_net']['loss_depth_weight']==cfg['loss_weights']['depth']==.5
    path = Path(cfg['control_anchors'])
    assert sha(path)==read(path.parent/'fit.json')['sha256']
    with np.load(path) as f:
        controls = torch.from_numpy(f['anchors'])
    # The legacy initializer supplies attention and feature projections only.
    model = NavsimPlannerV2A(cfg['visual_config'],torch.zeros_like(controls),auxiliary=False)
    model.planner_head = V4PlannerHead(model.planner_head,controls,cfg['energy'],cfg['use_truncated_diffusion'])
    model.load_nuimages(nuimages)
    return model


def training_forward(net,model,features,labels,cfg):
    with DeterministicSampling():
        out = net(features,return_details=True)
        depth = model.compute_depth_loss(labels['gt_depth'],out['depth'])/model.depth_net.loss_depth_weight
        raw = dict(depth=depth,**generation_losses(out,labels))
        raw['scorer'] = scorer_loss(out,labels,features['ego_status'])
        weighted = {k:v*cfg['loss_weights'][k] for k,v in raw.items()}
    return out,raw,weighted

