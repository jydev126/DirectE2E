"""Exact grouped V4 projection adapted to the V4-L 304x208 grid and LID bins."""
from mmdet3d.models.navsim_planner_v4l import depth_to_lid_index
import torch
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.fbbev.view_transformation.fb_mmp_projection import project_points


def table(values, rig):
    return values.index_select(0, rig).squeeze(0)


class Bucket(nn.Module):
    """Dense cells get wider buckets. A real sample is never discarded."""

    def __init__(self, width, pixels, depths):
        super().__init__()
        self.width = width
        self.register_buffer('pixels', pixels.flatten(1).int())
        self.register_buffer('depths', depths.flatten(1).int())

    def forward(self, features, probabilities, rig):
        f = features.index_select(1, table(self.pixels, rig))
        p = probabilities.index_select(1, table(self.depths, rig))
        return (f*p.unsqueeze(-1)).reshape(f.shape[0], -1, self.width, f.shape[2]).sum(2)


class StaticLift(nn.Module):
    def __init__(self, projection, k, ext):
        super().__init__()
        rigs, cameras = k.shape[:2]
        d, h, w = projection.frustum.shape[:3]
        # Use the model's actual frustum, floor convention and z limits.
        groups = []
        self.stats = []
        for i in range(rigs):
            x, y, z = projection.coordinates(k[i:i+1], ext[i:i+1]).unbind(-1)
            ix = ((x+52.)/.5).floor().long()
            iy = ((y+52.)/.5).floor().long()
            valid = (ix >= 0) & (ix < 304) & (iy >= 0) & (iy < 208) & (z >= -5.) & (z < 3.)
            depth = valid.flatten().nonzero().flatten()
            cells = (iy*304+ix).flatten()[depth]
            order = cells.argsort(stable=True)
            depth = depth[order]
            pixel = (depth//(d*h*w))*h*w + depth % (h*w)
            count = torch.bincount(cells, minlength=63232)
            groups.append((count, count.cumsum(0)-count, pixel, depth))
            self.stats.append(dict(points=int(count.sum()), max_per_cell=int(count.max()),
                                   dropped_at_12=int((count-12).relu().sum())))
        # All rigs share each group's capacity. Reorder cells back to y,x at the end.
        self.buckets = nn.ModuleList()
        restore = torch.full((rigs, 63232), -1, dtype=torch.long)
        base, lower = 0, 0
        while lower < max(s['max_per_cell'] for s in self.stats):
            width = max(4, lower*2)
            ids = [((n > lower) & (n <= width)).nonzero().flatten() for n, *_ in groups]
            size = max(map(len, ids))
            lower = width
            if not size:
                continue
            pixels = torch.full((rigs, size, width), cameras*h*w, dtype=torch.long)
            depths = torch.full_like(pixels, cameras*d*h*w)
            for i, (cell, (count, start, pixel, depth)) in enumerate(zip(ids, groups)):
                row, col = torch.where(torch.arange(width)[None] < count[cell, None])
                point = start[cell[row]] + col
                pixels[i, row, col], depths[i, row, col] = pixel[point], depth[point]
                restore[i, cell] = base + torch.arange(len(cell))
            base += size
            self.buckets.append(Bucket(width, pixels, depths))
        for i, (count, _, _, original) in enumerate(groups):
            # Check the entire coverage, including multiplicity and cell assignment.
            mapped = torch.cat([b.depths[i] for b in self.buckets])
            mapped = mapped[mapped < cameras*d*h*w]
            if not torch.equal(mapped.sort().values, original.sort().values):
                raise ValueError('LSS point loss or duplication')
            if not torch.equal(restore[i] >= 0, count > 0):
                raise ValueError('LSS cell loss')
        self.register_buffer('restore', restore.masked_fill(restore < 0, base).int())

    def forward(self, context, depth, rig):
        f = context.permute(0, 2, 3, 1).reshape(4, -1, context.shape[1])
        p = depth.reshape(4, -1)
        f = torch.cat((f, f.new_zeros(4, 1, f.shape[2])), 1)
        p = torch.cat((p, p.new_zeros(4, 1)), 1)
        cells = [bucket(f, p, rig) for bucket in self.buckets]
        cells.append(f.new_zeros(4, 1, f.shape[2]))
        bev = torch.cat(cells, 1).index_select(1, table(self.restore, rig))
        return bev.transpose(1, 2).reshape(4, -1, 208, 304)


class StaticBackward(nn.Module):
    """Project only valid samples. Keep both depth bins, interpolation and normalization."""

    def __init__(self, projection, params):
        super().__init__()
        self.refine = projection.refine
        self.alpha = projection.alpha
        uv, depth = project_points(projection.points, params)
        rigs, cameras = depth.shape[:2]
        u, v = uv.unbind(-1)
        valid = ((depth >= 1.) & (depth < 108.) & (u >= 0.) & (u <= 959.) &
                 (v >= 0.) & (v <= 559.))
        # Pad cameras to a common sample count, then regroup samples by BEV cell.
        q = int(valid.sum(-1).max())
        width = int(valid.reshape(rigs, cameras, 15808, 4).sum((1, 3)).max())
        grid = torch.full((rigs, cameras, q, 2), 2.)
        bins = torch.zeros(rigs, cameras, q, 2, dtype=torch.int32)
        interp = torch.zeros(rigs, cameras, q, 2)
        cells = torch.full((rigs, 15808, width), cameras*q, dtype=torch.int32)
        for i in range(rigs):
            cam, sample = torch.where(valid[i])
            slot = (valid[i].long().cumsum(-1)-1)[cam, sample]
            grid[i, cam, slot] = (uv[i, cam, sample]+.5)/uv.new_tensor([960., 560.])*2.-1.
            pos = (depth_to_lid_index(depth[i, cam, sample])-.5).clamp(0., 127.)
            lo = pos.floor().long()
            frac = pos-lo.float()
            pair = torch.stack((lo, (lo+1).clamp_max(127)), 1)
            bins[i, cam, slot] = ((cam[:, None]*128+pair)*q+slot[:, None]).int()
            interp[i, cam, slot] = torch.stack((1.-frac, frac), 1)
            cell = sample//4
            order = cell.argsort(stable=True)
            count = torch.bincount(cell, minlength=15808)
            rank = torch.arange(len(cell)) - (count.cumsum(0)-count)[cell[order]]
            cells[i, cell[order], rank] = (cam*q+slot)[order].int()
        self.register_buffer('grid', grid)
        self.register_buffer('bins', bins.flatten(1))
        self.register_buffer('interp', interp.reshape(rigs, 1, -1, 2))
        self.register_buffer('cells', cells.flatten(1))
        self.width = width

    def forward(self, context, depth, rig):
        grid = table(self.grid, rig).repeat(4, 1, 1).unsqueeze(2)
        f = F.grid_sample(context, grid, align_corners=False)
        p = F.grid_sample(depth, grid, align_corners=False)
        bins = p.reshape(4, -1).index_select(1, table(self.bins, rig))
        prob = (bins.reshape(4, -1, 2)*table(self.interp, rig)).sum(2, keepdim=True)
        feat = f.squeeze(3).transpose(1, 2).reshape(4, -1, 80)
        ids = table(self.cells, rig)

        def pool(values):
            padded = torch.cat((values, values.new_zeros(4, 1, values.shape[2])), 1)
            return padded.index_select(1, ids).reshape(4, 15808, self.width, -1).sum(2)

        bev = pool(feat*prob)/(pool(prob)+1e-6)
        bev = bev.transpose(1, 2).reshape(4, 80, 104, 152)
        return self.alpha*F.interpolate(self.refine(bev), size=(208, 304),
                                        mode='bilinear', align_corners=False)


