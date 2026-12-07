"""Static camera geometry and native PyTorch depth-aware backward projection."""
import torch
from torch import nn
import torch.nn.functional as F
from mmdet3d.models.builder import NECKS
from .forward_projection.view_transformer import LSSViewTransformerFunction


@NECKS.register_module()
class MMPForwardProjection(LSSViewTransformerFunction):
    def create_frustum(self, depth_cfg, input_size, downsample):
        h, w = input_size
        d = torch.arange(*depth_cfg, dtype=torch.float)
        y = (torch.arange(h//downsample)+.5)*downsample-.5
        x = (torch.arange(w//downsample)+.5)*downsample-.5
        dd, yy, xx = torch.meshgrid(d, y, x, indexing='ij')
        self.D = len(d)
        self.frustum = torch.stack((xx, yy, dd), -1)

    def voxel_pooling_prepare_v2(self, coor):
        # The inherited integer cast truncates small negative positions to zero.
        # Quantize by floor before passing to the established pool implementation.
        lower, step = self.grid_lower_bound.to(coor), self.grid_interval.to(coor)
        quantized = torch.floor((coor-lower)/step)
        return super().voxel_pooling_prepare_v2(lower+torch.where(quantized >= 0, quantized+.5, quantized-.5)*step)


def project_points(points, cam_params):
    rots, trans, intrinsics, post_rots, post_trans, bda = cam_params
    b, n = trans.shape[:2]
    p = points.to(rots).reshape(1, -1, 3).expand(b, -1, -1)
    p = torch.bmm(torch.linalg.inv(bda), p.transpose(1, 2)).transpose(1, 2)
    p = p[:, None].expand(-1, n, -1, -1)-trans[:, :, None]
    camera = torch.bmm(rots.reshape(-1, 3, 3).transpose(1, 2),
                       p.reshape(b*n, -1, 3).transpose(1, 2))
    depth = camera[:, 2].reshape(b, n, -1)
    uvw = torch.bmm(intrinsics.reshape(-1, 3, 3), camera)
    uvw = uvw/uvw[:, 2:3].clamp_min(1e-6)
    uvw[:, 2] = depth.reshape(b*n, -1)
    aug = torch.bmm(post_rots.reshape(-1, 3, 3), uvw).transpose(1, 2)
    aug = aug.reshape(b, n, -1, 3)+post_trans[:, :, None]
    return aug[..., :2], depth


class DepthAwareBackwardProjection(nn.Module):
    def __init__(self):
        super().__init__()
        yy, xx, zz = torch.meshgrid(torch.arange(64)-31.5, torch.arange(64)-15.5,
                                   torch.tensor([-1.5, -.5, .5, 1.5]), indexing='ij')
        self.register_buffer('points', torch.stack((xx, yy, zz), -1))
        self.refine = nn.Sequential(nn.Conv2d(80, 80, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(80), nn.ReLU())
        self.alpha = nn.Parameter(torch.tensor(.1))

    def forward(self, context, depth, cam_params):
        b, n, c, h, w = context.shape
        uv, d = project_points(self.points, cam_params)
        grid = (uv+.5)/uv.new_tensor([704., 256.])*2-1
        grid = grid.reshape(b*n, -1, 1, 2)
        f = F.grid_sample(context.reshape(b*n, c, h, w), grid, align_corners=False)
        probs = F.grid_sample(depth.reshape(b*n, 118, h, w), grid, align_corners=False)
        # Depth buckets use the same [1,60), step .5 representatives as LSS.
        index = ((d-1)/.5).reshape(b*n, -1)
        lo = index.floor().long().clamp(0, 117)
        hi = (lo+1).clamp_max(117)
        fraction = (index-index.floor())[:, None]
        p = probs[..., 0].gather(1, lo[:, None])*(1-fraction)+probs[..., 0].gather(1, hi[:, None])*fraction
        valid = (d >= 1) & (d < 60) & (uv[..., 0] >= 0) & (uv[..., 0] <= 703) & (uv[..., 1] >= 0) & (uv[..., 1] <= 255)
        weights = p.reshape(b, n, 1, 64, 64, 4)*valid.reshape(b, n, 1, 64, 64, 4)
        sampled = f.reshape(b, n, c, 64, 64, 4)
        bev = (sampled*weights).sum((1, 5))/(weights.sum((1, 5))+1e-6)
        return self.alpha*F.interpolate(self.refine(bev), size=(128, 128), mode='bilinear', align_corners=False)
