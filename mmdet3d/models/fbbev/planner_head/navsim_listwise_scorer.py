"""Command-isolated, permutation-equivariant reranking of frozen canonical paths."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .mmp_geometry import sample_bev

SUBSCORES = ('NC', 'DAC', 'EP', 'TTC', 'Comfort')


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))


def listwise_score(z_sub, z_im):
    """The sole training/inference S; no DDC, corridor or residual score."""
    if z_sub.shape[-1] != 5 or z_sub.shape[:-1] != z_im.shape:
        raise ValueError('Expected NC/DAC/EP/TTC/Comfort and one imitation logit')
    logq = F.logsigmoid(z_sub.float())
    weighted = logq[..., 2:5] + logq.new_tensor([5., 5., 2.]).log()
    return logq[..., 0] + logq[..., 1] + torch.logsumexp(weighted, -1) - math.log(12.) + .01 * F.log_softmax(z_im.float(), -1)


class InteractionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_norm = nn.LayerNorm(256)
        self.kv_norm = nn.LayerNorm(256)
        self.cross = nn.MultiheadAttention(256, 8, dropout=0., batch_first=True)
        self.self_norm = nn.LayerNorm(256)
        self.self_attn = nn.MultiheadAttention(256, 8, dropout=0., batch_first=True)
        self.ffn_norm = nn.LayerNorm(256)
        self.ffn = mlp(256, 1024, 256)

    def forward(self, q, global_tokens):
        context = self.kv_norm(global_tokens)
        q = q + self.cross(self.cross_norm(q), context, context, need_weights=False)[0]
        normalized = self.self_norm(q)
        q = q + self.self_attn(normalized, normalized, normalized, need_weights=False)[0]
        return q + self.ffn(self.ffn_norm(q))


class NavsimListwiseScorer(nn.Module):
    def __init__(self, command_dropout=.4):
        super().__init__()
        self.command_dropout = float(command_dropout)
        self.trajectory = mlp(32, 1024, 256)
        self.local_reduce = nn.Linear(256, 32)
        self.local_embed = nn.Sequential(nn.Linear(8 * 9 * 32, 256), nn.LayerNorm(256), nn.ReLU())
        self.global_embed = nn.Linear(256, 256)
        self.global_position = nn.Linear(2, 256)
        self.ego_embed = mlp(5, 128, 256)
        self.blocks = nn.ModuleList([InteractionBlock(), InteractionBlock()])
        self.out_norm = nn.LayerNorm(256)
        self.sub_heads = nn.ModuleList([mlp(256, 256, 1) for _ in SUBSCORES])
        self.command_embed = mlp(5, 128, 256)
        self.command_norm = nn.LayerNorm(256)
        self.command_gate = nn.Linear(256, 256)
        self.im_head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        x, y = torch.meshgrid(torch.tensor([-.5, 1.5, 3.5]), torch.tensor([-1., 0., 1.]), indexing='ij')
        self.register_buffer('body_offsets', torch.stack((x, y), -1).reshape(9, 2))
        y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing='ij')
        self.register_buffer('global_coords', torch.stack((x, y), -1).reshape(256, 2).float() / 8 - 15 / 16)

    def body_points(self, poses):
        yaw = poses[..., 2, None]
        offsets = self.body_offsets
        rotated = torch.stack((offsets[:, 0] * yaw.cos() - offsets[:, 1] * yaw.sin(),
                               offsets[:, 0] * yaw.sin() + offsets[:, 1] * yaw.cos()), -1)
        return poses[..., None, :2] + rotated

    def forward(self, bev, poses, ego_status, command, command_null=None):
        # Sample detached BEV before the learned projection: no grid_sample backward,
        # no coordinate optimization and no gradients to the frozen generator.
        bev, poses = bev.detach(), poses.detach()
        xy, yaw = poses[..., :2] / 50., poses[..., 2:3]
        q = self.trajectory(torch.cat((xy, yaw.sin(), yaw.cos()), -1).flatten(2))
        local = sample_bev(bev, self.body_points(poses))
        q = q + self.local_embed(self.local_reduce(local).flatten(2))
        null_ego = torch.zeros_like(ego_status[:, :1])
        q = q + self.ego_embed(torch.cat((ego_status, null_ego), -1))[:, None]
        glob = F.adaptive_avg_pool2d(bev, (16, 16)).flatten(2).transpose(1, 2)
        glob = self.global_embed(glob) + self.global_position(self.global_coords)[None]
        for block in self.blocks:
            q = block(q, glob)
        q = self.out_norm(q)
        z_sub = torch.cat([head(q) for head in self.sub_heads], -1)
        if command_null is None:
            command_null = torch.zeros_like(command[:, :1])
            if self.training:
                command_null = (torch.rand_like(command_null) < self.command_dropout).to(command)
        cmd = self.command_norm(self.command_embed(torch.cat((command * (1 - command_null), command_null), -1)))[:, None]
        z_im = self.im_head(q + self.command_gate(cmd).sigmoid() * cmd)[..., 0]
        score = listwise_score(z_sub, z_im)
        return dict(z_sub=z_sub, z_im=z_im, score=score, selected=score.argmax(-1))

    def parameter_counts(self):
        groups = dict(trajectory=['trajectory'], local=['local_reduce', 'local_embed'],
                      global_bev=['global_embed', 'global_position'], ego=['ego_embed'],
                      blocks=['blocks'], out_norm=['out_norm'], sub_heads=['sub_heads'],
                      command=['command_embed', 'command_norm', 'command_gate'], imitation=['im_head'])
        return {k: sum(p.numel() for name in names for p in getattr(self, name).parameters()) for k, names in groups.items()}
