"""V5-D shared refinement and independent, arbitrary-group physical scorer."""
import torch
from torch import nn
import torch.nn.functional as F

from .kinematic_bicycle import KinematicBicycle
from .navsim_v4_planner_head import energy
from .surface_field_v5d import FineProbe, MetricRoPE, SurfaceAttention, SurfaceWorldEncoder, mlp


def dynamic(state, ego):
    x, y, yaw = state['traj_8'].unbind(-1)
    t = torch.arange(1, 9, device=x.device).expand_as(x)/8.
    motion = torch.stack((t, x/50., y/20., yaw.sin(), yaw.cos(), state['v'][..., 4::5]/15.,
                          state['a_knots']/4., state['kappa_knots']/.2), -1)
    return torch.cat((motion, ego[:, None, None].expand(*x.shape, -1)), -1)


def global_read(reader, q, poses, world, rope):
    g = torch.cat((poses[..., :2], torch.full_like(poses[..., 2:], .5)), -1)
    return reader(q.flatten(1, 2), g.flatten(1, 2), world['S_world'], world['P_world'],
                  world['V_world'], rope).reshape_as(q)


class Footprint(nn.Module):
    def __init__(self):
        super().__init__()
        offsets = [(x, y) for y in (1.1485, -1.1485) for x in (4.049, 1.461, -1.127)]
        self.register_buffer('offsets', torch.tensor(offsets+[(2.5, 0.)]))
        self.register_buffer('heights', torch.tensor([.15, .85]))
        self.height = mlp(128, 128, 64)
        self.slots = nn.Embedding(7, 64)
        self.fuse = mlp(256, 256, 128)

    def points(self, poses):
        x, y, yaw = poses.unsqueeze(-2).unbind(-1)
        dx, dy = self.offsets.unbind(-1)
        cos, sin = yaw.cos(), yaw.sin()
        xy = torch.stack((x+dx*cos-dy*sin, y+dx*sin+dy*cos), -1)
        z = self.heights.expand(*xy.shape[:-1], 2)
        return torch.cat((xy.unsqueeze(-2).expand(*z.shape, 2), z[..., None]), -1)

    @staticmethod
    def sides(features):
        return torch.cat((features[..., :3, :].amax(-2), features[..., 3:6, :].amax(-2),
                          features[..., 6, :], features.mean(-2)), -1)

    def forward(self, poses, world, probe):
        points = self.points(poses)
        features = probe(world, points.flatten(1, 4)).view(*poses.shape[:-1], 7, 128)
        return self.fuse(self.sides(self.height(features)+self.slots.weight))


class DualAxis(nn.Module):
    """One tied round. Zero-initialized adaptive affine and temporal residual gate."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(384, 256)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(256, 3*256))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)
        self.norm = nn.LayerNorm(256, elementwise_affine=False)
        self.time = nn.MultiheadAttention(256, 8, batch_first=True)
        self.mode_norm = nn.LayerNorm(256)
        self.mode = nn.MultiheadAttention(256, 8, batch_first=True)
        self.broadcast = nn.Linear(256, 256)
        self.ff = nn.Sequential(nn.LayerNorm(256), mlp(256, 1024, 256))

    def forward(self, global_wp, local_wp, cond):
        x = self.input(torch.cat((global_wp, local_wp), -1))
        shift, scale, gate = self.adaln(cond).chunk(3, -1)
        h = (self.norm(x)*(1.+scale)+shift).flatten(0, 1)
        x = x + gate*self.time(h, h, h, need_weights=False)[0].view_as(x)
        modes = self.mode_norm(x.mean(2))
        update = self.mode(modes, modes, modes, need_weights=False)[0]
        x = x + self.broadcast(x).sigmoid()*update[:, :, None]
        return x+self.ff(x)


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = mlp(16, 256, 256)
        self.proposals = nn.Embedding(64, 256)
        self.rounds = nn.Embedding(3, 256)
        self.action = mlp(13, 128, 256)
        self.reader = SurfaceAttention(cross=True)
        self.footprint = Footprint()
        self.time_embed = mlp(1, 64, 128)
        t20 = torch.arange(1, 21)/5.
        t8 = torch.arange(1, 9)/2.
        self.register_buffer('times', t20[:, None]/4.)
        self.register_buffer('bias', -(t20[None]-t8[:, None]).square()/(2.*.4**2))
        self.local_q = nn.Linear(256, 128)
        self.local = nn.MultiheadAttention(128, 8, batch_first=True)
        self.axes = DualAxis()
        self.control = nn.ModuleList(nn.Linear(256, 2) for _ in range(3))
        for head in self.control:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, world, ego, z0, bike, rope, probe):
        vx = ego[:, 0]
        dropped = torch.zeros_like(ego[:, :1])
        if self.training:
            dropped = (torch.rand_like(dropped) < .4).float()
            ego = (ego+torch.randn_like(ego)*ego.new_tensor([.2, .2, .15, .15]))*(1.-dropped)
        cond = torch.cat((ego, dropped), -1)
        z = z0[None].expand(len(ego), -1, -1, -1)
        state = bike(z, vx)
        init = state['traj_8']
        q = self.anchor(init[..., :2].flatten(2))+self.proposals.weight
        layers = []
        time = self.time_embed(self.times)
        for i, head in enumerate(self.control):
            wp = global_read(self.reader, q[:, :, None]+self.action(dynamic(state, cond)),
                             state['traj_8'], world, rope)
            kv = (self.footprint(state['traj_20'], world, probe)+time).flatten(0, 1)
            local = self.local(self.local_q(wp).flatten(0, 1), kv, kv, need_weights=False,
                               attn_mask=self.bias)[0].view(*wp.shape[:3], 128)
            step = self.axes(wp, local, self.rounds.weight[i])
            q = step.mean(2)
            z = z+head(step)
            state = bike(z, vx)
            layers.append(state)
        return init, layers


class StepPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.feature = nn.Identity() if dim == 128 else nn.Linear(128, dim)
        self.attend = nn.Linear(dim, 1)

    def forward(self, steps):
        values = self.feature(steps)
        attentive = (self.attend(values).softmax(-2)*values).sum(-2)
        return torch.cat((values.amax(-2), attentive), -1)


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        road, knots = list(range(1, 40, 2)), list(range(4, 40, 5))
        union = sorted(set(road+knots))
        self.register_buffer('union', torch.tensor(union))
        self.register_buffer('idx20', torch.tensor([union.index(i) for i in road]))
        self.register_buffer('idx8', torch.tensor([union.index(i) for i in knots]))
        self.action = mlp(12, 128, 256)
        self.reader = SurfaceAttention(cross=True)
        self.footprint = Footprint()
        self.road_pool, self.col_pool = StepPool(128), StepPool(64)
        self.trajectory = mlp(8*5, 512, 256)
        self.ego = mlp(4, 128, 256)
        self.speed = mlp(1, 64, 128)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(256, 8, 1024, dropout=0.,
                                   activation='gelu', batch_first=True, norm_first=True) for _ in range(2))
        self.out_ln = nn.LayerNorm(256)
        self.road, self.col, self.hw = (mlp(n, 256, 1) for n in (512, 640, 768))
        self.command = mlp(5, 128, 256)
        self.gate = nn.Linear(256, 256)
        self.im = mlp(256, 256, 1)

    def forward(self, world, state, ego, command, rope, probe):
        state = {k: value.detach().float() for k, value in state.items()}
        ego = ego.detach().float()
        poses = state['traj_8']
        glob = global_read(self.reader, self.action(dynamic(state, ego)), poses, world, rope)
        # The wrapped heading in traj_8 and the continuous RK2 heading differ only modulo 2*pi.
        steps = self.footprint(state['traj_40'].index_select(2, self.union), world, probe)
        local_road = self.road_pool(steps.index_select(2, self.idx20))
        step8 = steps.index_select(2, self.idx8)
        local_col = self.col_pool(step8)
        traj = torch.cat((poses, state['v'][..., 4::5, None], state['kappa_knots'][..., None]), -1)
        q = self.trajectory(traj.flatten(2))+self.ego(ego)[:, None]+glob.mean(2)+local_road
        for block in self.blocks:
            q = block(q)
        q = self.out_ln(q)
        peak = glob.amax(2)
        speed = self.speed(ego[:, :1])[:, None].expand(-1, q.size(1), -1)
        safe = torch.cat((self.road(torch.cat((q, local_road), -1)),
                          self.col(torch.cat((q, peak, local_col), -1)),
                          self.hw(torch.cat((q, peak, speed, step8[:, :, 0]), -1))), -1)
        null = torch.zeros_like(command[:, :1])
        if self.training:
            null = (torch.rand_like(null) < .4).float()
        cond = self.command(torch.cat((command*(1.-null), null), -1))[:, None]
        return safe, self.im(q+self.gate(cond).sigmoid()*cond).squeeze(-1)


class SurfFieldV5DHead(nn.Module):
    def __init__(self, energy_cfg, z0):
        super().__init__()
        if z0.shape != (64, 8, 2) or not torch.isfinite(z0).all():
            raise ValueError('Invalid V4 control anchors')
        self.register_buffer('z0', z0.float())
        self.energy_cfg = energy_cfg
        self.rope = MetricRoPE()
        self.encoder = SurfaceWorldEncoder()
        self.probe = FineProbe()
        self.bike = KinematicBicycle()
        self.planner = Planner()
        self.scorer = Scorer()

    def score(self, world, state, ego, command):
        safe, im = self.scorer(world, state, ego, command, self.rope, self.probe)
        return dict(z_safe=safe, z_im=im, **energy(state, safe, im, **self.energy_cfg))

    def forward(self, ego_status, command, **observations):
        world = self.encoder(**observations, rope=self.rope)
        init, layers = self.planner(world, ego_status, self.z0, self.bike, self.rope, self.probe)
        result = self.score(world, layers[-1], ego_status, command)
        poses = layers[-1]['traj_8']
        selected = poses[torch.arange(len(poses), device=poses.device), result['selected']]
        return dict(layers=layers, traj_8_init=init, poses=selected, candidates=poses, **result)
