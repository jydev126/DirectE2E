"""V5-D scene-only metric field. All coordinates are relative to the rear axle."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def signed_log(x, scale):
    return torch.where(x >= 0, 1., -1.) * torch.log1p(x.abs() / scale)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def sigma(d):
    return (.08 * d.detach().clamp_min(1.)).clamp(.5, 4.)


def native_grid(u, v):
    return torch.stack(((u + .5) / 960. - 1., (v + .5) / 540. - 1.), -1)


def project(g, extrinsic, k):
    x, y, z = g[:, None].unbind(-1)

    def component(row):
        a, b, c, t = extrinsic[:, :, row, :, None].unbind(2)
        return a*x + b*y + c*z + t

    d = component(2)
    safe = d.clamp_min(.5)
    u = component(0)/safe * k[:, :, 0, 0, None] + k[:, :, 0, 2, None]
    v = component(1)/safe * k[:, :, 1, 1, None] + k[:, :, 1, 2, None]
    return d, safe, native_grid(u, v), torch.stack((u - 7., v - 7.), -1)/15.


def blocks(x):
    # [B, cameras, 72, 128, ...] -> four row-major shell samples per fine cell.
    b, c, _, _, *tail = x.shape
    return x.reshape(b, c, 36, 2, 64, 2, *tail).transpose(3, 4).reshape(b, c, 36, 64, 4, *tail)


def polar_bins(p):
    x, y, z = p.unbind(-1)
    r = (x.square() + y.square()).sqrt().clamp(.5, 150.)
    ring = (torch.log(r * 2) * (20 / math.log(300))).long().clamp(0, 19)
    # From -180 to +180 degrees: 2 rear, 6 right, 16 front, 6 left, 2 rear.
    a = torch.rad2deg(torch.atan2(y, x))
    sector = torch.where(a < -120, (a+180)/30,
             torch.where(a < -60, 2+(a+120)/10,
             torch.where(a < 60, 8+(a+60)/7.5,
             torch.where(a < 120, 24+(a-60)/10, 30+(a-120)/30))))
    return ((z > .45).long()*20 + ring)*32 + sector.long().remainder(32)


@torch.no_grad()
def surface_geometry(shell, ego2cam, k):
    med, near = shell.unbind(2)
    ok = (near > .5) & (near <= med) & (med < 150.)
    b, c = med.shape[:2]
    # Native pinhole K is diagonal apart from the principal point. Use R^T (d K^-1 u - t).
    v, u = torch.meshgrid(torch.arange(72, device=k.device)*15+7,
                          torch.arange(128, device=k.device)*15+7, indexing='ij')
    x = (u-k[..., 0, 2, None, None])/k[..., 0, 0, None, None]
    y = (v-k[..., 1, 2, None, None])/k[..., 1, 1, None, None]
    ray = torch.stack((x, y, torch.ones_like(x)), -1)
    xyz = ray*med[..., None] - ego2cam[:, :, None, None, :3, 3]
    rotation = ego2cam[..., :3, :3].reshape(b*c, 3, 3)
    points = torch.bmm(xyz.reshape(b*c, -1, 3), rotation).reshape_as(ray)
    valid, depths = blocks(ok), blocks(med)
    count = valid.sum(-1, keepdim=True)
    order = depths.masked_fill(~valid, torch.inf).argsort(dim=-1, stable=True)
    ref = order.gather(-1, count//2)
    depth = depths.gather(-1, ref)
    p4 = blocks(points)
    p = p4.gather(-2, ref[..., None].expand(*ref.shape, 3)).squeeze(-2)
    fine = count.squeeze(-1) > 0
    p = torch.where(fine[..., None], p, 0.)
    px, py, pz = p.unbind(-1)
    air = fine & (px >= -40.) & (px <= 150.) & (py.abs() <= 60.) & (pz >= -2.) & (pz <= 4.5)
    ray_ref = blocks(ray).gather(-2, ref[..., None].expand(*ref.shape, 3)).squeeze(-2)
    ray_ego = F.normalize(torch.bmm(ray_ref.reshape(b*c, -1, 3), rotation), dim=-1).reshape_as(p)
    offsets = signed_log((p4-p[..., None, :]).clamp(-50., 50.) * valid[..., None], .25)
    jump = ((depths-blocks(near))/sigma(depths)).clamp(0., 4.) * valid
    sub = torch.cat((offsets.flatten(-2), jump, valid.float(), ref//2-.5, ref%2-.5), -1)
    return dict(P_fine=points, V_ray=ok, V_fine=fine.unsqueeze(2).float(), p=p, sub=sub,
                ray=ray_ego, depth=depth.clamp_min(.5), air=air, index=polar_bins(p))


def pool_surface(p, tokens, index, valid):
    """Both passes use exactly the same membership. Invalid sources contribute zero."""
    b = len(p)
    flat = (index + torch.arange(b, device=p.device)[:, None, None, None]*1280).flatten()
    mask = valid.reshape(-1, 1).float()

    def reduce(values):
        src = values.reshape(len(flat), -1)
        return src.new_zeros(b*1280, src.size(1)).index_add_(0, flat, src*mask)

    count = reduce(mask)
    denom = count.clamp_min(1.)
    center = reduce(p)/denom
    diff = p.reshape(-1, 3)-center.index_select(0, flat)
    std = (reduce(diff.square())/denom + 1.e-4).sqrt()
    layer = (torch.arange(1280, device=p.device) >= 640).float().repeat(b)[:, None]
    stats = torch.cat((count.log1p(), std, layer), -1)
    return (center.view(b, 1280, 3), count.view(b, 1280) > 0, stats.view(b, 1280, 5),
            (reduce(tokens)/denom).view(b, 1280, -1))


class MetricRoPE(nn.Module):
    def __init__(self):
        super().__init__()
        groups = [(2., 32., .5, 4.)]*2 + [(8., 128., 1., 10.)]*3 + [(32., 400., 2.5, 20.)]*3
        def frequencies(lo, hi, n):
            return [2*math.pi/(lo*(hi/lo)**(i/(n-1))) for i in range(n)]
        self.register_buffer('freq', torch.tensor([frequencies(a, b, 6)*2 + frequencies(c, d, 4)
                                                   for a, b, c, d in groups]))
        self.register_buffer('axis', torch.tensor([0]*6+[1]*6+[2]*4))

    def forward(self, x, xyz):
        phase = xyz.index_select(-1, self.axis)[:, None]*self.freq[None, :, None]
        cos, sin = phase.cos(), phase.sin()
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*cos-b*sin, a*sin+b*cos), -1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(256, 2*688)
        self.out = nn.Linear(688, 256)

    def forward(self, x):
        a, b = self.gate(x).chunk(2, dim=-1)
        return self.out(F.silu(a)*b)


def bmm_heads(q, k):
    return torch.bmm(q.flatten(0, 1), k.flatten(0, 1)).view(*q.shape[:3], k.size(-1))


class SurfaceAttention(nn.Module):
    """Shared architecture, separate weights for each scene layer and downstream reader."""
    def __init__(self, *, cross):
        super().__init__()
        self.cross = cross
        self.norm = nn.LayerNorm(256)
        self.context_norm = nn.LayerNorm(256) if cross else None
        self.q = nn.Linear(256, 256)
        self.kv = nn.Linear(256, 512)
        self.q_norm, self.k_norm = nn.RMSNorm(32), nn.RMSNorm(32)
        self.out = nn.Linear(280 if cross else 256, 256)
        self.temporal = nn.Identity()
        self.ff = nn.Sequential(nn.LayerNorm(256), SwiGLU())

    def forward(self, query, g, scene, p, valid, rope, *, diagnostics=False):
        def heads(x):
            return x.reshape(len(x), -1, 8, 32).transpose(1, 2)

        h = self.norm(query)
        q = rope(self.q_norm(heads(self.q(h))), g)
        k, v = self.kv(self.context_norm(scene) if self.cross else h).chunk(2, -1)
        k = rope(self.k_norm(heads(k)), p)
        logits = bmm_heads(q, k.transpose(-1, -2))/math.sqrt(32.)
        mask = ~valid[:, None, None, :]
        weights = logits.masked_fill(mask, torch.finfo(logits.dtype).min/2).softmax(-1).masked_fill(mask, 0.)
        output = bmm_heads(weights, heads(v)).transpose(1, 2).flatten(2)
        if self.cross:
            # Single bmm over heads and queries, with TF32 disabled for the whole field.
            mean = torch.bmm(weights.flatten(1, 2), p).view(*weights.shape[:3], 3)
            delta = (mean-g[:, None])*valid.any(1)[:, None, None, None]
            output = torch.cat((output, signed_log(delta.transpose(1, 2).flatten(2), 1.)), -1)
        x = self.temporal(query+self.out(output))
        x = x+self.ff(x)
        if not self.cross:
            return x.masked_fill(~valid[..., None], 0.)
        return (x, delta) if diagnostics else x


class SurfaceWorldEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dino, self.dpt, self.coarse = nn.LayerNorm(384), nn.LayerNorm(64), nn.LayerNorm(384)
        self.sub = nn.Sequential(nn.LayerNorm(22), mlp(22, 32, 32))
        self.obs = nn.Sequential(nn.Linear(869, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256))
        self.stats = nn.Linear(5, 256)
        self.layers = nn.ModuleList(SurfaceAttention(cross=False) for _ in range(3))
        self.context = nn.Linear(256, 64)
        self.fine = nn.Sequential(nn.LayerNorm(320), mlp(320, 128, 96), nn.LayerNorm(96))

    def forward(self, dino_fine, dp_dpt_fine, dp_coarse, depth_shell, ego2cam, K, rope):
        shell = depth_shell.float()
        geo = surface_geometry(shell, ego2cam, K)
        fine = geo['V_fine'].movedim(2, -1)
        expanded = self.coarse(dp_coarse.float()).repeat_interleave(2, 2).repeat_interleave(2, 3)
        obs = torch.cat((self.dino(dino_fine.float()), self.dpt(dp_dpt_fine.float()), expanded,
                         self.sub(geo['sub']), geo['ray'], geo['depth'].log1p(),
                         torch.zeros_like(fine)), -1)
        tokens = self.obs(obs)*fine
        index, air = geo['index'], geo['air']
        p, valid, stats, mean = pool_surface(geo['p'], tokens, index, air)
        scene = (mean+self.stats(stats))*valid[..., None]
        for layer in self.layers:
            scene = layer(scene, p, scene, p, valid, rope)
        context = self.context(scene)*valid[..., None]
        ctx = context.gather(1, index.flatten(1)[..., None].expand(-1, -1, 64)).view(*index.shape, 64)
        use = air | (geo['p'][..., 2] > 4.5)
        field = self.fine(torch.cat((tokens, ctx*use[..., None]), -1))*fine
        return dict(S_world=scene, P_world=p, V_world=valid, F_fine=field.movedim(-1, 2).contiguous(),
                    V_fine=geo['V_fine'], D_shell=shell, P_fine=geo['P_fine'], V_ray=geo['V_ray'],
                    ego2cam=ego2cam, K=K)


@torch.no_grad()
def visibility(d, safe, grid, uv, world):
    u, v = (uv+.5).floor().long().unbind(-1)
    u, v = u.clamp(1, 126), v.clamp(1, 70)
    idx = v*128+u
    med, near = world['D_shell'].flatten(3).unbind(2)
    valid = (d > .5) & (grid.abs() <= 1.).all(-1) & world['V_ray'].flatten(2).gather(2, idx)
    sd = sigma(safe)
    dm, dn = (safe-med.gather(2, idx))/sd, (safe-near.gather(2, idx))/sd
    hit = (-.5*dm.square()).exp()
    free = torch.sigmoid(-2.*(dn+1.))*valid
    surf = torch.maximum(hit, (-.5*dn.square()).exp())*valid
    occ = torch.sigmoid(2.*(dn-1.))*(1.-hit)*valid
    visible = (surf+.25*free).clamp_max(1.)*valid
    border = .25+.75*(1.-grid.abs().amax(-1)).clamp_min(0.)
    strength = visible*border
    confidence = visible.amax(1)
    weight = confidence[:, None]*strength/(strength.sum(1, keepdim=True)+1.e-6)
    maximum, best = strength.max(1)
    summary = torch.stack((valid.any(1).float(), free.amax(1), surf.amax(1),
                           occ.amax(1)*(1.-free.amax(1))), -1)
    return dict(conf=confidence[..., None], weight=weight, best=best, has=maximum > 1.e-6,
                summary=summary, u=u, v=v, index=idx, sd=sd, free=free, occ=occ)


def sample_visual(world, grid, weight):
    b, c, n, _ = grid.shape
    xy = grid.reshape(b*c, n, 1, 2)
    def read(x):
        return F.grid_sample(x.flatten(0, 1), xy, align_corners=False, padding_mode='zeros')
    # The denominator depends on xy even though the mask itself is frozen.
    f = read(world['F_fine'])/read(world['V_fine']).clamp_min(.25)
    return (f.view(b, c, -1, n)*weight[:, :, None]).sum(1).transpose(1, 2)


def local_geometry(g, safe, uv, vis, world):
    b, c = safe.shape[:2]
    best = vis['best']
    def pick(x):
        return x.gather(1, best[:, None]).squeeze(1)
    base = (torch.arange(b, device=g.device)[:, None]*c + best)*9216 + pick(vis['index'])
    neighbors = base[..., None] + base.new_tensor([-129, -128, -127, -1, 0, 1, 127, 128, 129])
    valid = world['V_ray'].reshape(-1).index_select(0, neighbors.flatten()).view_as(neighbors)
    p = world['P_fine'].reshape(-1, 3).index_select(0, neighbors.flatten()).view(*neighbors.shape, 3)
    med, near = (x.reshape(-1).index_select(0, neighbors.flatten()).view_as(neighbors)
                 for x in world['D_shell'].unbind(2))
    d, sd = pick(safe)[..., None], pick(vis['sd'])[..., None]
    delta = signed_log(p-g[..., None, :], .25)*valid[..., None]
    margin = ((d-near)/sd).clamp(-4., 4.)*valid
    jump = ((med-near)/sd).clamp(0., 4.)*valid
    du = pick(uv[..., 0]-vis['u'])
    dv = pick(uv[..., 1]-vis['v'])
    ext = world['ego2cam']
    origin = -torch.bmm(ext[..., :3, 3].reshape(-1, 1, 3), ext[..., :3, :3].reshape(-1, 3, 3))
    origin = origin.view(b, c, 3).gather(1, best[..., None].expand(-1, -1, 3))
    ray = F.normalize(g-origin, dim=-1)
    geo = torch.cat((delta.flatten(-2), margin, jump, valid.float(), du[..., None], dv[..., None],
                     d.log1p(), ray), -1)
    return torch.where(vis['has'][..., None], geo, 0.)


class FineProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(160), mlp(160, 128, 64))
        self.fallback = mlp(4, 64, 64)

    def forward(self, world, g, *, diagnostics=False):
        d, safe, grid, uv = project(g, world['ego2cam'], world['K'])
        vis = visibility(d, safe, grid, uv, world)
        appearance = sample_visual(world, grid, vis['weight'])
        geometry = local_geometry(g, safe, uv, vis, world)
        feature = self.local(torch.cat((appearance, geometry, vis['summary']), -1))
        out = vis['conf']*feature + (1.-vis['conf'])*self.fallback(vis['summary'])
        return (out, appearance, vis) if diagnostics else out
