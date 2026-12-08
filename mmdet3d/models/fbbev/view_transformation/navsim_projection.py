"""Native Torch LSS and rear-axle BEV warp; never calls a custom pool kernel."""
import torch
from torch import nn
from torch.nn import functional as F
from ..planner_head.mmp_geometry import bev_grid


class NativeLSS(nn.Module):
    def __init__(self):
        super().__init__()
        d, y, x = torch.meshgrid(torch.arange(1., 60., .5),
                                 torch.arange(16.)*16+7.5,
                                 torch.arange(44.)*16+7.5, indexing='ij')
        self.register_buffer('frustum', torch.stack((x*d, y*d, d), -1))

    def coordinates(self, intrinsic, camera_to_ego):
        b, n = intrinsic.shape[:2]
        # The explicit double bmm also protects the PPU single-camera path.
        dtype = torch.float64 if b*n == 1 else intrinsic.dtype
        rays = self.frustum.to(dtype).reshape(1, -1, 3).expand(b*n, -1, -1)
        transform = torch.bmm(camera_to_ego[..., :3, :3].reshape(-1, 3, 3).to(dtype),
                              torch.linalg.inv(intrinsic.reshape(-1, 3, 3).to(dtype)))
        points = torch.bmm(transform, rays.transpose(1, 2)).transpose(1, 2)
        points = points + camera_to_ego[..., :3, 3].reshape(-1, 1, 3).to(dtype)
        return points.to(intrinsic.dtype).reshape(b, n, 118, 16, 44, 3)

    def forward(self, context, depth, intrinsic, camera_to_ego):
        b, n, c, h, w = context.shape
        xyz = self.coordinates(intrinsic, camera_to_ego)
        ix = torch.floor((xyz[..., 0]+16)/.5).long()
        iy = torch.floor((xyz[..., 1]+32)/.5).long()
        valid = (ix >= 0) & (ix < 128) & (iy >= 0) & (iy < 128) & (xyz[..., 2] >= -5) & (xyz[..., 2] < 3)
        outputs = []
        for batch in range(b):
            out = context.new_zeros(128*128, c)
            for camera in range(n):
                mask = valid[batch, camera].flatten()
                index = (iy[batch, camera]*128+ix[batch, camera]).flatten()[mask]
                pixel = torch.arange(h*w, device=context.device).expand(118, -1).reshape(-1)[mask]
                feature = context[batch, camera].flatten(1).T[pixel]
                weighted = feature * depth[batch, camera].flatten()[mask, None]
                out = out.index_add(0, index, weighted)
            outputs.append(out.T.reshape(c, 128, 128))
        return torch.stack(outputs)


def align_history(bev, ego_to_current):
    y, x = torch.meshgrid(torch.arange(128, device=bev.device, dtype=bev.dtype)*.5-31.75,
                          torch.arange(128, device=bev.device, dtype=bev.dtype)*.5-15.75, indexing='ij')
    current = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), -1)
    previous = torch.bmm(torch.linalg.inv(ego_to_current),
                         current.reshape(1, -1, 4).expand(bev.size(0), -1, -1).transpose(1, 2)).transpose(1, 2)
    grid = bev_grid(previous[..., :2]).reshape(-1, 128, 128, 2)
    mask = (grid.abs() <= 1).all(-1)[:, None].to(bev)
    return F.grid_sample(bev, grid, mode='bilinear', padding_mode='zeros', align_corners=False), mask
