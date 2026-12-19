"""Four independent surface fields, one current-frame update and a road-only residual."""
import math
import time

import torch
from torch import nn

from .navsim_v4_planner_head import energy
from .surf_field_v5d_head import SurfFieldV5DHead
from .surface_field_v5d import (bmm_heads, mlp, pool_surface, project, sigma,
                                surface_geometry, visibility)

FIELDS = ('dino_fine', 'dp_dpt_fine', 'dp_coarse', 'depth_shell', 'ego2cam', 'K')


def transform(points, matrix, inverse=False):
    """Row vectors, matrix maps the historical rear axle to the current one."""
    r, t = matrix[:, :3, :3], matrix[:, None, :3, 3]
    return torch.bmm(points-t, r) if inverse else torch.bmm(points, r.transpose(1, 2))+t


@torch.no_grad()
def representatives(p, air, index, centers, occupied):
    """Stable lexicographic order by bucket, squared distance, then camera/row/col."""
    b = len(p)
    p, index = p.reshape(b, -1, 3), index.reshape(b, -1)
    diff = p-centers.gather(1, index[..., None].expand(-1, -1, 3))
    distance = diff.square().sum(-1).masked_fill(~air.reshape_as(index), torch.inf)
    order = distance.argsort(dim=1, stable=True)
    keys, perm = index.gather(1, order).sort(dim=1, stable=True)
    buckets = torch.arange(1280, device=p.device).expand(b, -1).contiguous()
    start = torch.searchsorted(keys, buckets).clamp_max(index.size(1)-1)
    pos = order.gather(1, perm.gather(1, start))
    return p.gather(1, pos[..., None].expand(-1, -1, 3)).masked_fill(~occupied[..., None], 0.)


@torch.no_grad()
def ray_geometry(world):
    geo = surface_geometry(world['D_shell'], world['ego2cam'], world['K'])
    p, air, index = (geo[k] for k in ('p', 'air', 'index'))
    rep = representatives(p, air, index, world['P_world'], world['V_world'])
    stats = pool_surface(p, p[..., :1], index, air)[2]
    error = (rep-world['P_world']).norm(dim=-1, keepdim=True)
    return rep, torch.cat((stats[..., 1:4], error), -1).log1p()


def evidence(vis):
    return torch.cat((vis['summary'], vis['conf']), -1)


def pose_features(age, matrices):
    return torch.stack((age/1.5, matrices[..., 1, 0], matrices[..., 0, 0]-1.), -1)


class TemporalCrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose, self.ray = mlp(3, 64, 256), mlp(9, 64, 256)
        self.query_norm, self.key_norm = nn.LayerNorm(256), nn.LayerNorm(256)
        self.q, self.kv = nn.Linear(256, 256), nn.Linear(256, 512)
        self.q_norm, self.k_norm = nn.RMSNorm(32), nn.RMSNorm(32)
        self.out = nn.Linear(256, 256)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, world, hist, transforms, age, mask, rope, rays, stats, chunk=160):
        b = len(mask)
        def heads(x):
            return x.reshape(b, -1, 8, 32).transpose(1, 2)

        def align(key):
            return transform(hist[key], transforms.flatten(0, 1)).view(b, -1, 3)

        valid = (hist['V_world'].view(b, 3, -1) & mask[..., None]).flatten(1)
        stats['history_slots'] = valid.sum(1).float().mean()
        pose = self.pose(pose_features(age, transforms))
        h = (hist['S_world'].detach().view(b, 3, 1280, 256)+pose[:, :, None]).flatten(1, 2)
        if rays:
            v = evidence(visibility(*project(align('rep'), world['ego2cam'], world['K']), world))
            r = torch.cat((v, hist['spread'].view(b, -1, 4)), -1)
            h = h+self.ray(r)*valid[..., None]
            means = (v*valid[..., None]).sum((0, 1))/valid.sum().clamp_min(1)
            stats.update(zip(('seen', 'free', 'surf', 'occ', 'conf'), means.unbind()))
        s = world['S_world']
        q = rope(self.q_norm(heads(self.q(self.query_norm(s)))), world['P_world'])
        k, v = self.kv(self.key_norm(h)).chunk(2, -1)
        k = rope(self.k_norm(heads(k)), align('P_world')).transpose(-2, -1)
        v = heads(v)
        invalid = ~valid[:, None, None, :]
        pieces = []
        for block in q.split(chunk, dim=2):
            logits = bmm_heads(block, k)/math.sqrt(32)
            weights = logits.masked_fill(invalid, -1e30).softmax(-1).masked_fill(invalid, 0.)
            pieces.append(bmm_heads(weights, v))
        attended = torch.cat(pieces, 2).transpose(1, 2).flatten(2)
        use = world['V_world'] & valid.any(1, keepdim=True)
        delta = self.out(attended).masked_fill(~use[..., None], 0.)
        stats['global_norm'] = delta.detach().norm()
        return s+delta


@torch.no_grad()
def continuous_occlusion(world, g):
    d, safe, grid, uv = project(g, world['ego2cam'], world['K'])
    base = uv.floor()
    frac = uv-base
    near_shell = world['D_shell'].flatten(3)
    supported = torch.ones_like(safe)
    sd = sigma(safe)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        u, v = (base.long()+uv.new_tensor([du, dv], dtype=torch.long)).unbind(-1)
        inside = (u >= 0) & (u < 128) & (v >= 0) & (v < 72)
        idx = torch.where(inside, v*128+u, 0)
        valid = inside & world['V_ray'].flatten(2).gather(2, idx)
        med, near = (x.gather(2, idx) for x in near_shell.unbind(2))
        hit = (-.5*((safe-med)/sd).square()).exp()
        occ = torch.sigmoid(2.*((safe-near)/sd-1.))*(1.-hit)*valid
        positive = (frac[..., 0] > 0 if du else frac[..., 0] < 1) & (
                    frac[..., 1] > 0 if dv else frac[..., 1] < 1)
        supported = torch.minimum(supported, torch.where(positive, occ, 1.))
    return (supported*(d > .5)*(grid.abs() <= 1.).all(-1)).amax(1)


def need_weight(v, occ):
    seen, free, surf = v[..., :3].unbind(-1)
    return (1.-seen+seen*occ)*(1.-free)*(1.-surf)


def support_weight(v, valid):
    seen, free, surf, occ = v[..., :4].unbind(-1)
    return valid*seen*surf*(1.-occ)*(1.-free)


class RoadHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = mlp(149, 64, 33)
        self.out = nn.Linear(64, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    @staticmethod
    @torch.no_grad()
    def read(probe, field, g):
        out, _, vis = probe(field, g, diagnostics=True)
        return out, evidence(vis)

    def forward(self, world, state, probe, footprint, chunk=1024):
        hist, transforms, age, mask = world['local_history']
        points = footprint.points(state['traj_40'].detach()[:, :, 1::2])[..., 0, :]
        b, count = points.shape[:2]
        slots = torch.eye(7, device=points.device).repeat(20*count, 1)
        times = (torch.arange(1, 21, device=points.device)/20.).repeat_interleave(7).repeat(count)
        tags = torch.cat((slots, times[:, None]), 1)
        pose = pose_features(age, transforms)
        chunks, measurements = [], []
        for offset in range(0, len(tags), chunk):
            g = points.flatten(1, 3)[:, offset:offset+chunk]
            x, v = self.read(probe, world, g)
            need = need_weight(v, continuous_occlusion(world, g))
            contributions = []
            for j in (2, 1):
                y, hv = self.read(probe, hist[j], transform(g, transforms[:, j], inverse=True))
                support = support_weight(hv, mask[:, j, None])
                weight = need*support*(-age[:, j, None]).exp()
                features = torch.cat((x, y, v, hv, pose[:, j, None].expand(b, g.size(1), -1),
                                      tags[None, offset:offset+chunk].expand(b, -1, -1)), -1)
                gate, values = self.mix(features).split([1, 32], -1)
                contributions.append(weight[..., None]*gate.sigmoid()*values)
                measurements.append(torch.stack((need.sum(), support.sum(), weight.sum())))
            chunks.append(sum(contributions))
        u = torch.cat(chunks, 1).view(b, count, 140, 32)
        delta = self.out(torch.cat((u.mean(2), u.amax(2)), -1)).squeeze(-1)
        stats = world['stats']
        stats.update(zip(('need', 'support', 'weight'), (sum(measurements)/(2*b*len(tags))).unbind()))
        stats.update(local_mean=u.detach().abs().mean(), road_norm=delta.detach().norm())
        return delta


class TemporalHead(SurfFieldV5DHead):
    def __init__(self, energy_cfg, z0, *, global_history=True, ray_features=True, road_history=True):
        super().__init__(energy_cfg, z0)
        self.switch(global_history, ray_features, road_history)
        self.temporal = TemporalCrossAttention()
        self.road_history_head = RoadHistory()

    def switch(self, global_history, ray_features, road_history):
        if ray_features and not global_history:
            raise ValueError('ray_features requires global_history')
        self.global_history, self.ray_features, self.road_history = global_history, ray_features, road_history

    @torch.no_grad()
    def history(self, current, inputs, refs):
        # Current rows always lead the unique table. Take the unmodified scene, never S_new.
        device = current['K'].device
        fields = []
        if self.global_history:
            fields += ['S_world', 'P_world', 'V_world']
        if self.road_history:
            fields += ['D_shell', 'V_ray', 'P_fine', 'F_fine', 'V_fine', 'ego2cam', 'K']
        def keep(w):
            part = {k: w[k].detach() for k in fields}
            if self.ray_features:
                part['rep'], part['spread'] = ray_geometry(w)
            return part

        pieces = [keep(current)]
        for i in range(0, len(inputs['history_K']), 8):
            batch = {k: inputs['history_'+k][i:i+8].to(device, non_blocking=True) for k in FIELDS}
            pieces.append(keep(self.encoder(**batch, rope=self.rope)))
            del batch
        glob, local = {}, {}
        for key in pieces[0]:
            table = torch.cat([p[key] for p in pieces])
            if key in ('S_world', 'P_world', 'V_world', 'rep', 'spread'):
                glob[key] = table.index_select(0, refs.flatten())
            else:
                for j in (1, 2):
                    local.setdefault(j, {})[key] = table.index_select(0, refs[:, j])
        return glob, local

    def build_world(self, inputs):
        current = self.encoder(**{k: inputs[k] for k in FIELDS}, rope=self.rope)
        if not (self.global_history or self.road_history):
            return current
        age, transforms = inputs['age'].detach(), inputs['ego_to_current'].detach()[:, :3]
        mask = inputs['history_valid']
        if self.training:
            # Drawn outside the model from an epoch/rank-specific generator.
            mask = mask & inputs['keep_history'][:, None]
        stats = {}
        if current['K'].is_cuda:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        start = time.monotonic()
        hist, local = self.history(current, inputs, inputs['history_index'])
        if current['K'].is_cuda:
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end)/1000.
        else:
            elapsed = time.monotonic()-start
        stats['history_s'] = age.new_tensor(elapsed)
        world = dict(current, stats=stats)
        if self.global_history:
            world['S_world'] = self.temporal(current, hist, transforms, age, mask, self.rope,
                                             self.ray_features, stats)
        if self.road_history:
            world['local_history'] = local, transforms, age, mask
        return world

    def score(self, world, state, ego, command):
        safe, im = self.scorer(world, state, ego, command, self.rope, self.probe)
        if self.road_history:
            delta = self.road_history_head(world, state, self.probe, self.scorer.footprint)
            safe = torch.stack((safe[..., 0]+delta, safe[..., 1], safe[..., 2]), -1)
        return dict(z_safe=safe, z_im=im, **energy(state, safe, im, **self.energy_cfg))

    def forward(self, ego_status, command, **observations):
        if not (self.global_history or self.road_history):
            return super().forward(ego_status, command, **{k: observations[k] for k in FIELDS})
        world = self.build_world(observations)
        init, layers = self.planner(world, ego_status, self.z0, self.bike, self.rope, self.probe)
        result = self.score(world, layers[-1], ego_status, command)
        poses = layers[-1]['traj_8']
        selected = poses[torch.arange(len(poses), device=poses.device), result['selected']]
        return dict(layers=layers, traj_8_init=init, poses=selected, candidates=poses,
                    temporal_stats=world['stats'], **result)
