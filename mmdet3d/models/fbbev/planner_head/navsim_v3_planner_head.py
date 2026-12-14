"""Command-agnostic V3-A refinement with a detached-coordinate physical scorer."""
import torch
from torch import nn
from torch.nn import functional as F

from .mmp_geometry import sample_bev
from .navsim_mmp_head import NavsimMMPHeadV2A, mlp
from .navsim_listwise_scorer import InteractionBlock
from .physical_potential_losses import kinematics


def progress(poses, z_im):
    ends = poses[..., -1, :2].float()
    mean = (ends * z_im.float().softmax(-1)[..., None]).sum(1)
    length = mean.norm(dim=-1, keepdim=True)
    direction = mean / length.clamp_min(1.)
    proj = F.relu((ends * direction[:, None]).sum(-1))
    return torch.where(length < 1., 0., proj / (proj.amax(1, keepdim=True) + 1.))


def energy(poses, ego, z_safe, z_im, alpha_col=1.5, alpha_hw=.5, w_im=.1, w_prog=0., w_jerk=.02):
    road, col, hw = F.logsigmoid(z_safe.float()).unbind(-1)
    penalty = kinematics(poses, ego)[2].mean(-1)
    fixed = road + alpha_col * col + alpha_hw * hw - w_jerk * penalty
    log_im = z_im.float().log_softmax(-1)
    prog = progress(poses, z_im)
    score = fixed + w_im * log_im + w_prog * prog
    return dict(fixed=fixed, log_im=log_im, progress=prog, score=score, selected=score.argmax(-1))


class PhysicalScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.trajectory = mlp(32, 512, 256)
        self.local_reduce = nn.Linear(256, 32)
        self.local_embed = nn.Sequential(nn.Linear(2304, 256), nn.LayerNorm(256), nn.ReLU())
        self.global_embed = nn.Linear(256, 256)
        self.global_position = nn.Linear(2, 256)
        self.ego_embed = mlp(4, 128, 256)
        self.blocks = nn.ModuleList([InteractionBlock(), InteractionBlock()])
        self.out_ln = nn.LayerNorm(256)
        self.safety = nn.ModuleList([mlp(512, 256, 1) for _ in range(3)])
        self.command_embed = mlp(5, 128, 256)
        self.command_gate = nn.Linear(256, 256)
        self.im = mlp(256, 256, 1)
        x, y = torch.meshgrid(torch.tensor([-.5, 1.5, 3.5]), torch.arange(-1., 2.), indexing='ij')
        self.register_buffer('offsets', torch.stack((x, y), -1).reshape(9, 2))
        y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing='ij')
        self.register_buffer('coords', torch.stack((x, y), -1).reshape(256, 2).float() / 8 - 15/16)

    def forward(self, bev, poses, ego, command):
        poses = poses.detach().float()
        yaw = poses[..., 2:3]
        cs, sn = yaw.cos(), yaw.sin()
        query = self.trajectory(torch.cat((poses[..., :2] / 50., sn, cs), -1).flatten(2))
        x, y = self.offsets.unbind(-1)
        grid = poses[..., None, :2] + torch.stack((x * cs - y * sn, x * sn + y * cs), -1)
        local = self.local_embed(self.local_reduce(sample_bev(bev, grid)).flatten(2))
        q = query + local + self.ego_embed(ego)[:, None]
        glob = F.adaptive_avg_pool2d(bev, (16, 16)).flatten(2).transpose(1, 2)
        context = self.global_embed(glob) + self.global_position(self.coords)[None]
        for block in self.blocks:
            q = block(q, context)
        q = self.out_ln(q)
        features = torch.cat((q, local), -1)
        safe = torch.cat([head(features) for head in self.safety], -1)
        null = torch.zeros_like(command[:, :1])
        if self.training:
            null = (torch.rand_like(null) < .4).to(command)
        cond = self.command_embed(torch.cat((command * (1. - null), null), -1))[:, None]
        im = self.im(q + self.command_gate(cond).sigmoid() * cond).squeeze(-1)
        return safe, im


class V3PlannerHead(nn.Module):
    def __init__(self, generator, energy_cfg, use_truncated_diffusion=False):
        super().__init__()
        if use_truncated_diffusion:
            raise NotImplementedError('V3-A is deterministic')
        if not isinstance(generator, NavsimMMPHeadV2A) or generator.num_steps != 8:
            raise ValueError('Expected the eight-step MMP generator')
        # Adopt only the generator submodules. No legacy scorer parameters in state/optimizer.
        for key in ('anchor_embed', 'proposals', 'ego_embed', 'global_downsample', 'global_position', 'layers'):
            setattr(self, key, getattr(generator, key))
        self.register_buffer('anchors_64_disp', generator.anchors_64_disp)
        self.scorer = PhysicalScorer()
        self.energy_cfg = energy_cfg

    def generate(self, bev, ego, permutation=None):
        b = len(bev)
        dropped = torch.zeros_like(ego[:, :1])
        if self.training:
            dropped = (torch.rand_like(dropped) < .4).to(ego)
            ego = (ego + torch.randn_like(ego) * ego.new_tensor([.2, .2, .15, .15])) * (1. - dropped)
        ego = self.ego_embed(torch.cat((ego, dropped), -1))
        glob = self.global_downsample(bev).flatten(2).transpose(1, 2)
        glob = glob + self.global_position(self.scorer.coords)[None]
        disp = self.anchors_64_disp
        q = self.anchor_embed(disp.cumsum(1).flatten(1)) + self.proposals.weight
        if permutation is not None:
            disp, q = disp[permutation], q[permutation]
        disp = disp[None].expand(b, -1, -1, -1)
        q = q[None].expand(b, -1, -1)
        heading = None
        layers = []
        for layer in self.layers:
            q, disp, heading = layer(q, disp, bev, glob, ego, heading)
            xy = disp.cumsum(2)
            yaw = torch.atan2(heading[..., 0], heading[..., 1])
            poses = torch.cat((xy, yaw[..., None]), -1)
            layers.append(dict(disp=disp, traj=xy, heading=heading, poses=poses))
        return layers

    def forward(self, bev, ego_status, command, permutation=None):
        layers = self.generate(bev, ego_status, permutation)
        poses = layers[-1]['poses']
        safe, im = self.scorer(bev, poses.detach(), ego_status, command)
        with torch.no_grad():
            choice = energy(poses.detach(), ego_status, safe, im, **self.energy_cfg)
        selected = poses[torch.arange(len(bev), device=bev.device), choice['selected']]
        return dict(layers=layers, poses=selected, z_safe=safe, z_im=im, **choice)
