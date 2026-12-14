"""Token input for the V4 planner. Keep V4 names so surviving weights load strictly."""
import torch
from torch import nn
from torch.nn import functional as F

from .kinematic_bicycle import KinematicBicycle
from .navsim_mmp_head import DecoderLayer, mlp
from .navsim_v3_planner_head import PhysicalScorer
from .navsim_v4_planner_head import ControlLayer, energy


class Ego3DRoPE(nn.Module):
    def __init__(self, head_dim=32):
        super().__init__()
        if head_dim % 32 or head_dim < 32:
            raise ValueError('Expected even 7:6:3 split')
        self.dims = tuple(head_dim * weight // 16 for weight in (7, 6, 3))
        for axis, dim in enumerate(self.dims):
            inv = 1000. ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
            self.register_buffer(f'freq{axis}', inv, persistent=False)

    def forward(self, heads, xyz):
        parts = []
        for axis, feat in enumerate(heads.split(self.dims, -1)):
            angle = (xyz[..., axis:axis+1].float()/10.) * getattr(self, f'freq{axis}')
            c, s = angle.cos().to(heads.dtype), angle.sin().to(heads.dtype)
            a, b = feat.chunk(2, -1)
            parts.extend([a*c - b*s, b*c + a*s])
        return torch.cat(parts, -1)


class Ego3DCrossAttention(nn.MultiheadAttention):
    """Reuse packed V4 QKV/out parameters. Each of eight heads reads one waypoint."""
    def __init__(self):
        super().__init__(256, 8, batch_first=True)
        self.rope = Ego3DRoPE(self.head_dim)

    def forward(self, query, context, poses, xyz, valid):
        weights = self.in_proj_weight.chunk(3)
        biases = self.in_proj_bias.chunk(3)

        def project(x, i):
            value = F.linear(x, weights[i], biases[i])
            return value.reshape(x.shape[0], x.shape[1], 8, 32).transpose(1, 2)

        xy = poses.detach()[..., :2]
        qxyz = torch.cat([xy, torch.zeros_like(xy[..., :1])], -1).transpose(1, 2)
        q = self.rope(project(query, 0), qxyz)
        k = self.rope(project(context, 1), xyz[:, None])
        v = project(context, 2)
        logits = (q @ k.transpose(-1, -2)) * (32. ** -.5)
        mask = valid[:, None, None, :]
        weights_attn = logits.masked_fill(~mask, torch.finfo(logits.dtype).min / 2).softmax(-1)
        out = (weights_attn.masked_fill(~mask, 0.) @ v).transpose(1, 2).reshape_as(query)
        out = self.out_proj(out)
        return torch.where(valid.any(-1)[:, None, None], out, torch.zeros_like(out))


def sample_tokens(tokens, points):
    """Four-neighbor interpolation directly at V4's existing local query locations.

    The integer neighbor choice is discrete. Recompute continuous weights so
    offsets and trajectory coordinates keep their original local-sampling gradients.
    """
    features, xyz, valid = tokens
    xy = xyz[..., :2].float()
    grid = points.flatten(1, -2)
    with torch.no_grad():
        distance = (grid.square().sum(-1, keepdim=True) + xy.square().sum(-1)[:, None]
                    - 2. * torch.bmm(grid, xy.transpose(1, 2)))
        indices = distance.masked_fill(~valid[:, None], 1.e8).topk(4, largest=False).indices
    batch = torch.arange(grid.shape[0], device=grid.device)[:, None, None]
    delta = grid.unsqueeze(2) - xy[batch, indices]
    inv = valid[batch, indices].float() / (.01 + delta.square().sum(-1))
    w = inv / inv.sum(-1, keepdim=True).clamp_min(1.e-8)
    output = (features[batch, indices] * w[..., None]).sum(-2)
    return output.reshape(*points.shape[:-1], 256)


class TokenControlLayer(ControlLayer):
    def __init__(self, offsets):
        super().__init__(DecoderLayer(), offsets)
        self.cross = Ego3DCrossAttention()

    def forward(self, q, poses, tokens, ego):
        b, k = q.shape[:2]
        offsets = self.offset(q).reshape(b, k, 8, 9, 2).tanh()*q.new_tensor([3., 2.])
        dx, dy = (offsets+self.base_offsets).unbind(-1)
        yaw = poses[..., 2, None]
        c, s = yaw.cos(), yaw.sin()
        grid = poses[..., None, :2]+torch.stack([dx*c-dy*s, dx*s+dy*c], -1)
        weights = self.weights(q).reshape(b, k, 8, 9).softmax(-1)
        local = (sample_tokens(tokens, grid)*weights[..., None]).sum(-2)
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


class TokenScorer(PhysicalScorer):
    def __init__(self):
        super().__init__()
        del self.global_position, self.coords
        for block in self.blocks:
            block.cross = Ego3DCrossAttention()

    def forward(self, tokens, poses, ego, command):
        poses = poses.detach().float()
        yaw = poses[..., 2:3]
        cs, sn = yaw.cos(), yaw.sin()
        query = self.trajectory(torch.cat((poses[..., :2] / 50., sn, cs), -1).flatten(2))
        x, y = self.offsets.unbind(-1)
        grid = poses[..., None, :2] + torch.stack((x * cs - y * sn, x * sn + y * cs), -1)
        local = self.local_embed(self.local_reduce(sample_tokens(tokens, grid)).flatten(2))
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


class Ego3DRoPEV5Head(nn.Module):
    def __init__(self, energy_cfg):
        super().__init__()
        self.energy_cfg = energy_cfg
        self.vis_proj = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256))
        self.register_buffer('z0', torch.zeros(64, 8, 2))
        self.bike = KinematicBicycle()
        self.anchor_embed = mlp(16, 256, 256)
        self.proposals = nn.Embedding(64, 256)
        self.ego_embed = mlp(5, 128, 256)
        self.scorer = TokenScorer()
        self.layers = nn.ModuleList(TokenControlLayer(self.scorer.offsets) for _ in range(3))

    def load_planner(self, state):
        # Check both directions. Only spatial downsampling and absolute position are gone.
        excluded = ('global_downsample.', 'global_position.', 'scorer.global_position.', 'scorer.coords')
        source = {name.removeprefix('planner_head.'): tensor for name, tensor in state.items()
                  if name.startswith('planner_head.')}
        saved = {k: v for k, v in source.items() if not k.startswith(excluded)}
        saved.update({'vis_proj.'+k: v for k, v in self.vis_proj.state_dict().items()})
        self.load_state_dict(saved, strict=True)

    def forward(self, ego_status, command, dino_feat, ego_xyz, valid_mask):
        tokens = (self.vis_proj(dino_feat.float()), ego_xyz, valid_mask)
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
            q, dz = layer(q, poses, tokens, embedded)
            z = z+dz
            result = self.bike(z, vx)
            poses = result['traj_8']
            layers.append(result)
        safe, im = self.scorer(tokens, poses.detach(), ego_status, command)
        if torch.onnx.is_in_onnx_export():
            # Legacy ONNX exporter lacks aten::diff. V4 uses w_prog=0.
            cfg = self.energy_cfg
            if cfg['w_prog'] != 0:
                raise ValueError('This export requires default V4 selection')
            a, k = result['a_knots'], result['kappa_knots']
            jerk = (a[..., 1:] - a[..., :-1]) / .5
            rate = (k[..., 1:] - k[..., :-1]) / .5
            penalty = (F.relu(jerk.abs()-4.).square()+F.relu(rate.abs()-.15).square()).mean(-1)
            road, col, hw = F.logsigmoid(safe).unbind(-1)
            fixed = cfg['alpha_road']*road + cfg['alpha_col']*col + cfg['alpha_hw']*hw - cfg['w_jerk']*penalty
            score = fixed + cfg['w_im']*im.log_softmax(-1)
            choice = dict(score=score, selected=score.argmax(-1))
        else:
            choice = energy(layers[-1], safe, im, **self.energy_cfg)
        selected = poses.gather(1, choice['selected'][:, None, None, None].expand(-1, 1, 8, 3)).squeeze(1)
        return dict(layers=layers, traj_8_init=init, poses=selected, candidates=poses,
                    z_safe=safe, z_im=im, **choice)
