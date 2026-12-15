"""Single-frame perspective features for the V4 control generator and independent scorer."""
import torch
from torch import nn
from torch.nn import functional as F

from .ego3d_rope_v5_head import Ego3DCrossAttention
from .kinematic_bicycle import KinematicBicycle
from .navsim_mmp_head import DecoderLayer, mlp
from .navsim_v3_planner_head import PhysicalScorer
from .navsim_v4_planner_head import ControlLayer, energy


class PerspectiveShellSampler(nn.Module):
    """Query both heights at the same XY. All camera reductions precede height fusion."""
    z_levels = (0., .8)

    def __init__(self):
        super().__init__()
        self.geo_proj = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 256))
        nn.init.zeros_(self.geo_proj[-1].weight)
        nn.init.zeros_(self.geo_proj[-1].bias)
        self.fuse_z = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256))

    @staticmethod
    def project(pts_xy, ego2cam, K):
        # Scalar products avoid the vendor's batch-one broadcast matmul path.
        x, y = pts_xy[:, None, :, None, :].unbind(-1)
        z = pts_xy.new_tensor(PerspectiveShellSampler.z_levels)

        def coordinate(i):
            a, b, c, t = ego2cam[:, :, None, None, i].unbind(-1)
            return a*x + b*y + c*z + t

        xc, yc, d = (coordinate(i) for i in range(3))
        safe = d.clamp_min(.5)
        u = (K[:, :, None, None, 0, 0]*xc + K[:, :, None, None, 0, 2]*d) / safe
        v = (K[:, :, None, None, 1, 1]*yc + K[:, :, None, None, 1, 2]*d) / safe
        un, vn = 2.*(u+.5)/1920. - 1., 2.*(v+.5)/1080. - 1.
        fov = (d > .5) & (un.abs() <= 1.) & (vn.abs() <= 1.)
        return torch.stack((un, vn), -1), d, fov

    def aggregate(self, pts_xy, vis_maps, depth_shell, ego2cam, K):
        grid, d, fov = self.project(pts_xy, ego2cam, K)
        b, n, q = grid.shape[:3]
        grid = grid.reshape(b*n, q, 2, 2)
        features = F.grid_sample(vis_maps.flatten(0, 1), grid, mode='bilinear',
                                 padding_mode='zeros', align_corners=False)
        features = features.transpose(1, 2).transpose(2, 3).reshape(b, n, q, 2, 256)
        with torch.no_grad():
            shell = F.grid_sample(depth_shell.float().flatten(0, 1).unsqueeze(1), grid.detach(),
                                  mode='nearest', padding_mode='zeros', align_corners=False)
            shell = shell.reshape_as(d)
            valid = fov & (shell > .5) & (shell < 150.)
        delta = d - shell
        sigma = (.08*d.detach().clamp_min(1.)).clamp(.5, 4.)
        surf = torch.exp(-.5*(delta/sigma).square()) * valid
        free = torch.sigmoid((-delta-sigma)/(.5*sigma)) * valid
        occ = torch.sigmoid((delta-sigma)/(.5*sigma)) * valid
        weight = surf / surf.sum(1, keepdim=True).clamp_min(1.)
        appearance = (features * weight.unsqueeze(-1)).sum(1)
        free_max = free.max(1).values
        state = torch.stack((valid.any(1).float(), free_max, surf.max(1).values,
                             occ.max(1).values*(1.-free_max)), -1)
        return appearance, state

    def forward(self, pts_xy, vis_maps, depth_shell, ego2cam, K):
        appearance, state = self.aggregate(pts_xy, vis_maps, depth_shell, ego2cam, K)
        return self.fuse_z((appearance + self.geo_proj(state)).flatten(-2))


class DualProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.dino_ln = nn.LayerNorm(384)
        self.dp_ln = nn.LayerNorm(384)
        self.project = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256))

    def forward(self, dino, dp):
        fused = torch.cat((self.dino_ln(dino.float()), self.dp_ln(dp.float())), -1)
        return self.project(fused).permute(0, 1, 4, 2, 3).contiguous()


def local_features(sampler, grid, maps):
    values = sampler(grid.flatten(1, -2), *maps)
    return values.reshape(*grid.shape[:-1], 256)


class ShellControlLayer(ControlLayer):
    def __init__(self, offsets):
        super().__init__(DecoderLayer(), offsets)
        self.cross = Ego3DCrossAttention()

    def forward(self, q, poses, tokens, ego, sampler, maps):
        b, k = q.shape[:2]
        offsets = self.offset(q).reshape(b, k, 8, 9, 2).tanh()*q.new_tensor([3., 2.])
        dx, dy = (offsets+self.base_offsets).unbind(-1)
        yaw = poses[..., 2, None]
        c, s = yaw.cos(), yaw.sin()
        grid = poses[..., None, :2]+torch.stack([dx*c-dy*s, dx*s+dy*c], -1)
        weights = self.weights(q).reshape(b, k, 8, 9).softmax(-1)
        local = (local_features(sampler, grid, maps)*weights[..., None]).sum(-2)
        local = self.local_embed(self.local_reduce(local).flatten(2))
        features, xyz, valid = tokens
        scene = self.cross(self.cross_q_norm(q), self.cross_kv_norm(features), poses, xyz, valid)
        q = self.norms[0](q)
        for norm, gate, value in zip(self.norms[1:], self.gates, (local, scene, ego[:, None])):
            value = norm(value)
            q = q + gate(value).sigmoid()*value
        h = self.self_norm(q)
        q = q+self.self_attn(h, h, h, need_weights=False)[0]
        q = q+self.ffn(self.ffn_norm(q))
        return q, self.control(q).reshape(b, k, 8, 2)


class ShellScorer(PhysicalScorer):
    def __init__(self):
        super().__init__()
        del self.global_position, self.coords
        for block in self.blocks:
            block.cross = Ego3DCrossAttention()

    def forward(self, tokens, poses, ego, command, sampler, maps):
        poses = poses.detach().float()
        yaw = poses[..., 2:3]
        cs, sn = yaw.cos(), yaw.sin()
        query = self.trajectory(torch.cat((poses[..., :2] / 50., sn, cs), -1).flatten(2))
        x, y = self.offsets.unbind(-1)
        grid = poses[..., None, :2] + torch.stack((x * cs - y * sn, x * sn + y * cs), -1)
        local = self.local_embed(self.local_reduce(local_features(sampler, grid, maps)).flatten(2))
        q = query + local + self.ego_embed(ego)[:, None]
        features, xyz, valid = tokens
        context = self.global_embed(features)
        for block in self.blocks:
            q = q + block.cross(block.cross_norm(q), block.kv_norm(context), poses, xyz, valid)
            h = block.self_norm(q)
            q = q + block.self_attn(h, h, h, need_weights=False)[0]
            q = q + block.ffn(block.ffn_norm(q))
        q = self.out_ln(q)
        features = torch.cat((q, local), -1)
        safe = torch.cat([head(features) for head in self.safety], -1)
        null = torch.zeros_like(command[:, :1])
        if self.training:
            null = (torch.rand_like(null) < .4).to(command)
        cond = self.command_embed(torch.cat((command * (1. - null), null), -1))[:, None]
        im = self.im(q + self.command_gate(cond).sigmoid() * cond).squeeze(-1)
        return safe, im


class PerspectiveShellV5BHead(nn.Module):
    def __init__(self, energy_cfg):
        super().__init__()
        self.energy_cfg = energy_cfg
        self.vis_proj = DualProjection()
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
        new = ('vis_proj.', 'sampler.')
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
        tokens = (vis_maps.permute(0, 1, 3, 4, 2).reshape(vis_maps.shape[0], 3584, 256),
                  ego_xyz.flatten(1, 3).float(), valid_mask.flatten(1))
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
