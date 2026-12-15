"""NAVSIM V5-C. Dense 3D scene memory and two independent local visibility models."""
import torch
from torch import nn
from torch.nn import functional as F

from .ego3d_rope_v5_head import Ego3DRoPE
from .kinematic_bicycle import KinematicBicycle
from .navsim_mmp_head import mlp
from .navsim_v4_planner_head import energy
from .perspective_shell_v5b_head import (DualProjection, PerspectiveShellSampler as RaySampler,
                                         ShellControlLayer, ShellScorer)


class SceneAttention(nn.Module):
    """All heads share a physical position per scene slot or camera patch."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(256, 256)
        self.k = nn.Linear(256, 256)
        self.v = nn.Linear(256, 256)
        self.out = nn.Linear(256, 256)
        self.rope = Ego3DRoPE()

    @staticmethod
    def heads(x):
        return x.unflatten(-1, (8, 32)).transpose(1, 2)

    def forward(self, query, context, q_xyz, k_xyz, valid=None):
        q = self.rope(self.heads(self.q(query)), q_xyz[:, None])
        k = self.rope(self.heads(self.k(context)), k_xyz[:, None])
        v = self.heads(self.v(context))
        logits = (q @ k.transpose(-1, -2)) * (32. ** -.5)
        if valid is None:
            weights = logits.softmax(-1)
        else:
            blocked = ~valid[:, None, None, :]
            # A finite sentinel keeps the all-invalid softmax and its derivative finite.
            weights = logits.masked_fill(blocked, torch.finfo(logits.dtype).min / 2).softmax(-1)
            weights = weights.masked_fill(blocked, 0.)
        out = self.out((weights @ v).transpose(1, 2).reshape_as(query))
        if valid is not None:
            out = out.masked_fill(~valid.any(-1)[:, None, None], 0.)  # include output bias
        return out


class SceneLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(256)
        self.token_norm = nn.LayerNorm(256)
        self.camera_attn = SceneAttention()
        self.self_norm = nn.LayerNorm(256)
        self.self_attn = SceneAttention()
        self.ffn = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))

    def forward(self, slots, anchors, raw, xyz, valid):
        slots = slots + self.camera_attn(self.query_norm(slots), self.token_norm(raw), anchors, xyz, valid)
        h = self.self_norm(slots)
        slots = slots + self.self_attn(h, h, anchors, anchors)
        return slots + self.ffn(slots)


class SceneLatentEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        core = torch.cartesian_prod(torch.arange(-14, 80, 4), torch.arange(-30, 32, 4))
        far = torch.cartesian_prod(torch.arange(84, 152, 8), torch.arange(-21, 24, 6))
        xy = torch.cat((core, far)).float()
        self.register_buffer('anchor_xyz', F.pad(xy, (0, 1))[None])
        self.latent_init = nn.Parameter(torch.empty(1, 456, 256))
        nn.init.trunc_normal_(self.latent_init, std=.02)
        self.layers = nn.ModuleList(SceneLayer() for _ in range(2))
        self.norm = nn.LayerNorm(256)

    def forward(self, raw_tokens, ego_xyz, valid_mask):
        slots = self.latent_init.expand(raw_tokens.size(0), -1, -1)
        for layer in self.layers:
            slots = layer(slots, self.anchor_xyz, raw_tokens, ego_xyz, valid_mask)
        return self.norm(slots)


class PerspectiveShellSampler(RaySampler):
    """Sample a common differentiable image grid. Only the obstacle stream gates by range."""
    sigma_z = .45

    def __init__(self):
        super().__init__()
        self.geo_proj_ground = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 256))
        nn.init.zeros_(self.geo_proj_ground[-1].weight)
        nn.init.zeros_(self.geo_proj_ground[-1].bias)

    @staticmethod
    @torch.no_grad()
    def ground_height(pts_xy, ego2cam, d_safe, d_shell):
        # z_query = 0. Keep the same scalar projection order as RaySampler.project.
        r, t = ego2cam[..., :3, :3], ego2cam[..., :3, 3]
        x, y = pts_xy.detach()[:, None, :, None, :].unbind(-1)
        pts_cam = r[:, :, None, :, 0]*x + r[:, :, None, :, 1]*y + t[:, :, None]
        hit_cam = pts_cam.detach() * (d_shell / d_safe.detach()).unsqueeze(-1)
        r_c2e = r.transpose(-2, -1)
        t_c2e = -(r_c2e @ t.unsqueeze(-1)).squeeze(-1)
        return torch.einsum('bnc,bnqc->bnq', r_c2e[..., 2, :], hit_cam) + t_c2e[..., 2:3]

    @classmethod
    def ground(cls, z, valid):
        s = cls.sigma_z
        ground = torch.exp(-.5*(z/s).square()) * valid
        occ = torch.sigmoid((z-s)/(.5*s)) * valid
        drop = torch.sigmoid((-z-s)/(.5*s)) * valid
        hit = ground.max(1).values
        state = torch.stack((valid.any(1).float(), hit, occ.max(1).values*(1.-hit),
                             drop.max(1).values*(1.-hit)), -1)
        return ground, state

    @staticmethod
    def obstacle(d, shell, valid):
        delta = d - shell
        sigma = (.08*d.detach().clamp_min(1.)).clamp(.5, 4.)
        surf = torch.exp(-.5*(delta/sigma).square()) * valid
        free = torch.sigmoid((-delta-sigma)/(.5*sigma)) * valid
        occ = torch.sigmoid((delta-sigma)/(.5*sigma)) * valid
        free_max = free.max(1).values
        state = torch.stack((valid.any(1).float(), free_max, surf.max(1).values,
                             occ.max(1).values*(1.-free_max)), -1)
        return surf, state

    def aggregate(self, pts_xy, vis_maps, depth_shell, ego2cam, K):
        grid, d, fov = self.project(pts_xy, ego2cam, K)
        b, n, q = grid.shape[:3]
        grid = grid.reshape(b*n, q, 2, 2)
        features = F.grid_sample(vis_maps.flatten(0, 1), grid, mode='bilinear',
                                 padding_mode='zeros', align_corners=False)
        features = features.transpose(1, 2).transpose(2, 3).reshape(b, n, q, 2, 256)
        with torch.no_grad():
            shell = F.grid_sample(depth_shell.float().flatten(0, 1).unsqueeze(1), grid.detach(),
                                  mode='nearest', padding_mode='zeros', align_corners=False).reshape_as(d)
            valid = fov & (shell > .5) & (shell < 150.)
            z = self.ground_height(pts_xy, ego2cam, d[..., 0].clamp_min(.5), shell[..., 0])
            ground, g_state = self.ground(z, valid[..., 0])
        surf, o_state = self.obstacle(d[..., 1], shell[..., 1], valid[..., 1])
        probs = torch.stack((ground, surf), -1)
        weights = probs / probs.sum(1, keepdim=True).clamp_min(1.)
        return (features * weights.unsqueeze(-1)).sum(1), torch.stack((g_state, o_state), -2)

    def forward(self, pts_xy, vis_maps, depth_shell, ego2cam, K):
        appearance, state = self.aggregate(pts_xy, vis_maps, depth_shell, ego2cam, K)
        ground = appearance[..., 0, :] + self.geo_proj_ground(state[..., 0, :])
        obstacle = appearance[..., 1, :] + self.geo_proj(state[..., 1, :])
        return self.fuse_z(torch.cat((ground, obstacle), -1))


class SceneLatentV5CHead(nn.Module):
    def __init__(self, energy_cfg):
        super().__init__()
        self.energy_cfg = energy_cfg
        self.vis_proj = DualProjection()
        self.encoder = SceneLatentEncoder()
        self.sampler = PerspectiveShellSampler()
        self.register_buffer('z0', torch.zeros(64, 8, 2))
        self.bike = KinematicBicycle()
        self.anchor_embed = mlp(16, 256, 256)
        self.proposals = nn.Embedding(64, 256)
        self.ego_embed = mlp(5, 128, 256)
        self.scorer = ShellScorer()
        self.layers = nn.ModuleList(ShellControlLayer(self.scorer.offsets) for _ in range(3))

    def load_planner(self, state):
        # Check both directions. Only spatial downsampling and absolute position are gone.
        excluded = ('global_downsample.', 'global_position.', 'scorer.global_position.', 'scorer.coords')
        source = {name.removeprefix('planner_head.'): tensor for name, tensor in state.items()
                  if name.startswith('planner_head.')}
        saved = {k: v for k, v in source.items() if not k.startswith(excluded)}
        new = ('vis_proj.', 'sampler.', 'encoder.')
        params = {k for k, _ in self.named_parameters() if not k.startswith(new)}
        buffers = set(self.state_dict()) - params
        buffers = {k for k in buffers if not k.startswith(new)}
        if (len(params), len(buffers)) != (227, 6) or set(saved) != params | buffers:
            raise ValueError('Expected exactly 227 V4 parameters and six persistent buffers')
        saved.update({k: v for k, v in self.state_dict().items() if k.startswith(new)})
        self.load_state_dict(saved, strict=True)

    def forward(self, ego_status, command, dino_feat, dp_feat, depth_shell, ego_xyz, valid_mask, ego2cam, K):
        vis_maps = self.vis_proj(dino_feat, dp_feat)
        maps = (vis_maps, depth_shell.float(), ego2cam, K)
        raw_tokens = vis_maps.permute(0, 1, 3, 4, 2).reshape(vis_maps.shape[0], 3584, 256)
        scene = self.encoder(raw_tokens, ego_xyz.flatten(1, 3).float(), valid_mask.flatten(1))
        anchors = self.encoder.anchor_xyz.expand(scene.size(0), -1, -1)
        tokens = (scene, anchors, scene.new_ones(scene.shape[:2], dtype=torch.bool))
        vx = ego_status[:, 0]
        ego = ego_status
        dropped = torch.zeros_like(ego[:, :1])
        if self.training:
            dropped = (torch.rand_like(dropped)<.4).to(ego)
            ego = (ego+torch.randn_like(ego)*ego.new_tensor([.2, .2, .15, .15]))*(1.-dropped)
        embedded = self.ego_embed(torch.cat((ego, dropped), -1))
        z = self.z0[None].expand(ego.shape[0], -1, -1, -1)
        init = self.bike(z, vx)['traj_8']
        q = self.anchor_embed(init[..., :2].flatten(2))+self.proposals.weight[None]
        poses = init
        layers = []
        for layer in self.layers:
            q, dz = layer(q, poses, tokens, embedded, self.sampler, maps)
            z = z+dz
            result = self.bike(z, vx)
            poses = result['traj_8']
            layers.append(result)
        safe, im = self.scorer(tokens, poses.detach(), ego_status, command, self.sampler, maps)
        choice = energy(layers[-1], safe, im, **self.energy_cfg)
        selected = poses.gather(1, choice['selected'][:, None, None, None].expand(-1, 1, 8, 3)).squeeze(1)
        return dict(layers=layers, traj_8_init=init, poses=selected, candidates=poses,
                    z_safe=safe, z_im=im, **choice)
