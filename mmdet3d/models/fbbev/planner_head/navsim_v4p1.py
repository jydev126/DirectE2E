"""Opt-in V4 Scorer extension. The released V4 modules stay byte-identical."""
import torch
from torch import nn
import torch.nn.functional as F

from .navsim_v4_planner_head import control_costs


class ProgressScorer(nn.Module):
    def __init__(self, scorer, detach):
        super().__init__()
        # Expose exactly the original 256-D imitation input, including the same
        # sampled command mask and gate. Keep its original projection intact.
        self.shared = scorer
        self.im = scorer.im
        self.shared.im = nn.Identity()
        self.progress_head = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128),
                                           nn.SiLU(), nn.Linear(128, 1))
        self.progress_detach_shared_feat = detach

    @property
    def coords(self):
        return self.shared.coords

    def forward(self, bev, poses, ego, command):
        safe, features = self.shared(bev, poses.detach(), ego, command)
        im = self.im(features).squeeze(-1)
        if self.progress_detach_shared_feat:
            features = features.detach()
        return safe, im, self.progress_head(features).squeeze(-1)


@torch.no_grad()
def select(z_safe, z_im, z_prog, jerk_norm, *, alpha_road, alpha_col, alpha_hw,
           w_jerk, w_im, w_prog, T_road=1., T_col=1., T_hw=1., T_im=1., im_clip=None, im_topk=0, std_floor=.5):
    if min(T_road, T_col, T_hw, T_im) <= 0:
        raise ValueError('temperatures must be positive')
    z = z_safe.float()
    road, col, hw = F.logsigmoid(z / z.new_tensor([T_road, T_col, T_hw])).unbind(-1)
    fixed = alpha_road * road + alpha_col * col + alpha_hw * hw - w_jerk * jerk_norm
    im = z_im.float()
    log_im = im.log_softmax(-1)
    imitation = w_im * log_im
    if im_clip is not None or T_im != 1. or im_topk:
        # P0 A2b uses centered logits. A2a/c cap the weighted deficit
        # in score units, optionally normalized by population std of top K.
        imitation = w_im * (im - im.amax(-1, keepdim=True)) / T_im
        if im_topk:
            if im_topk not in (16, 64) or std_floor <= 0:
                raise ValueError('invalid P0 top-K normalization')
            std = im.topk(im_topk).values.std(-1, correction=0, keepdim=True)
            imitation = imitation / std.clamp_min(std_floor)
        if im_clip is not None:
            if im_clip <= 0:
                raise ValueError('im_clip must be positive')
            imitation = im_clip * torch.tanh(imitation / im_clip)
    progress = z_prog.float().sigmoid()
    score = fixed + imitation - w_prog * (1. - progress)
    return dict(fixed=fixed, log_im=log_im, imitation=imitation, progress=progress, jerk_norm=jerk_norm,
                score=score, selected=score.argmax(-1))


class ProgressPlanner(nn.Module):
    """Own a private V4 instance. Delegate the entire generator to V4."""
    def __init__(self, v4, cfg):
        super().__init__()
        self.v4 = v4
        v4.scorer = ProgressScorer(v4.scorer, cfg['progress_detach_shared_feat'])
        self.energy_cfg = {**cfg['energy'], **cfg['inference']}

    @property
    def scorer(self):
        return self.v4.scorer

    def forward(self, bev, ego_status, command, permutation=None):
        init, layers = self.v4.generate(bev, ego_status, permutation)
        poses = layers[-1]['traj_8']
        safe, im, prog = self.scorer(bev, poses.detach(), ego_status, command)
        with torch.no_grad():
            choice = select(safe, im, prog, control_costs(layers[-1])[1], **self.energy_cfg)
            rows = torch.arange(len(bev), device=bev.device)
        return dict(layers=layers, traj_8_init=init, poses=poses[rows, choice['selected']],
                    z_safe=safe, z_im=im, z_prog=prog, **choice)
