"""V4-A only. Shared camera encoder, native-resolution dual lifting, unchanged V4 head."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from . import build_neck
from .navsim_planner_v2a import NavsimPlannerV2A
from .fbbev.planner_head.navsim_v4_planner_head import V4PlannerHead
from .fbbev.view_transformation.fb_mmp_projection import project_points
from .fbbev.view_transformation.navsim_projection import NativeLSS, align_history


class DINOv3ConvNeXt(nn.Module):
    def __init__(self, weights, variant='small', mode='frozen'):
        super().__init__()
        import timm
        from safetensors.torch import load_file

        if variant not in ('small', 'tiny'):
            raise ValueError(variant)
        path, expected = weights[variant]
        with open(path, 'rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected:
            raise ValueError(f'Wrong DINOv3 weights: {path}')
        name = f'convnext_{variant}.dinov3_lvd1689m'
        # Keep the pretrained final channel norm, disable spatial pooling.
        self.net = timm.create_model(name, pretrained=False, num_classes=0, global_pool='')
        state = load_file(path)
        keys = self.net.load_state_dict(state, strict=True)
        self.audit = dict(model=name, timm=timm.__version__, sha256=digest, entries=len(state),
                          missing=keys.missing_keys, unexpected=keys.unexpected_keys,
                          parameters=sum(p.numel() for p in self.parameters()))
        if mode not in ('trainable', 'frozen', 'stage4_detach_depth'):
            raise ValueError(mode)
        self.mode = mode
        self.requires_grad_(mode == 'trainable')
        if mode == 'stage4_detach_depth':
            self.net.stages[3].requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode if self.mode == 'trainable' else False)
        if self.mode == 'stage4_detach_depth':
            self.net.stages[3].train(mode)
        return self

    def forward(self, x):
        def first_three(image):
            y = self.net.stem(image)
            outputs = []
            for i in range(3):
                y = self.net.stages[i](y)
                outputs.append(y)
            return outputs

        if self.mode == 'trainable':
            outputs = first_three(x)
        else:
            with torch.no_grad():
                outputs = first_three(x)
        # The pretrained output norm stays fixed in stage4 mode, but passes
        # the planning gradient through to stage 4.
        outputs.append(self.net.head.norm(self.net.stages[3](outputs[-1])))
        return tuple(outputs)


class FrontLSS(NativeLSS):
    """Keep NativeLSS.forward (voxel validity, floor and index_add) at 32 x 88."""
    def __init__(self):
        super().__init__()
        d, y, x = torch.meshgrid(torch.arange(1., 60., .5), torch.arange(32.)*16+7.5,
                                 torch.arange(88.)*16+7.5, indexing='ij')
        self.frustum = torch.stack((x*d, y*d, d), -1)

    def coordinates(self, intrinsic, camera_to_ego):
        b, n = intrinsic.shape[:2]
        dtype = torch.float64 if b*n == 1 else intrinsic.dtype
        rays = self.frustum.to(dtype).reshape(1, -1, 3).expand(b*n, -1, -1)
        r = camera_to_ego[..., :3, :3].reshape(-1, 3, 3).to(dtype)
        t = camera_to_ego[..., :3, 3].reshape(-1, 1, 3).to(dtype)
        # Closed form inverse of the rectified upper triangular pinhole matrix.
        k = intrinsic.reshape(-1, 3, 3).to(dtype)
        fx, skew, cx = k[:, 0].unbind(-1)
        fy, cy = k[:, 1, 1], k[:, 1, 2]
        zero = torch.zeros_like(fx)
        inv = torch.stack((1/fx, -skew/(fx*fy), (skew*cy/fy-cx)/fx,
                           zero, 1/fy, -cy/fy, zero, zero, torch.ones_like(fx)), -1)
        xyz = torch.bmm(torch.bmm(r, inv.view(-1, 3, 3)), rays.transpose(1, 2)).transpose(1, 2) + t
        return xyz.to(intrinsic.dtype).reshape(b, n, *self.frustum.shape)


def camera_params(k, pose):
    b, n = k.shape[:2]
    eye = torch.eye(3, device=k.device, dtype=k.dtype)
    return (pose[..., :3, :3], pose[..., :3, 3], k, eye.expand(b, n, 3, 3),
            k.new_zeros(b, n, 3), eye.expand(b, 3, 3))


def backward_samples(points, context, depth, params):
    """Sample each scale independently. Leave camera and height reductions to the caller."""
    b, n, c, h, w = context.shape
    uv, d = project_points(points, params)
    size = uv.new_tensor([w*16, h*16])
    grid = ((uv+.5)/size*2-1).reshape(b*n, -1, 1, 2)
    sampled = F.grid_sample(context.flatten(0, 1), grid, align_corners=False)
    probs = F.grid_sample(depth.flatten(0, 1), grid, align_corners=False)[..., 0]
    index = ((d-1)/.5).reshape(b*n, 1, -1)
    lo = index.floor().long().clamp(0, 117)
    hi = (lo+1).clamp_max(117)
    fraction = index-index.floor()
    p = probs.gather(1, lo)*(1-fraction) + probs.gather(1, hi)*fraction
    valid = (d >= 1) & (d < 60) & ((uv >= 0) & (uv <= size-1)).all(-1)
    shape = points.shape[:-1]
    weights = p.reshape(b, n, 1, *shape)*valid.reshape(b, n, 1, *shape)
    return sampled.reshape(b, n, c, *shape), weights


def backward_bev(module, groups):
    features, weights = zip(*(backward_samples(module.points, *group) for group in groups))
    f, w = torch.cat(features, 1), torch.cat(weights, 1)
    # One denominator, one epsilon and one nonlinear refinement over all eight cameras.
    bev = (f*w).sum((1, 5))/(w.sum((1, 5))+1e-6)
    return module.alpha*F.interpolate(module.refine(bev), size=(128, 128), mode='bilinear', align_corners=False)


class NavsimPlannerV4A(NavsimPlannerV2A):
    def __init__(self, cfg, controls):
        spec = cfg['v4a']
        # Preserve V4's random initialization sequence for every unchanged module.
        super().__init__(spec['base'], torch.zeros_like(controls), auxiliary=False)
        self.planner_head = V4PlannerHead(self.planner_head, controls, cfg['energy'], cfg['use_truncated_diffusion'])
        self.backbone_mode = spec['backbone_mode']
        self.img_backbone = DINOv3ConvNeXt(spec['weights'], spec['variant'], self.backbone_mode)
        # V4 CustomFPN uses the two deepest levels, with a single stride-16 output.
        self.img_neck = build_neck(dict(cfg['model']['img_neck'], in_channels=spec['in_channels'][2:]))
        self.front_projection = FrontLSS()
        self.image_mean = torch.tensor(spec['rgb_mean']).view(1, 3, 1, 1)
        self.image_std = torch.tensor(spec['rgb_std']).view(1, 3, 1, 1)

    def normalize(self, rgb):
        return (rgb.flatten(0, 1).float()/255.-self.image_mean)/self.image_std

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_mode == 'frozen':
            self.img_backbone.eval()
        return self

    def depth_context(self, feature, mlp):
        if self.backbone_mode != 'stage4_detach_depth' or not torch.is_grad_enabled():
            return self.depth_net(feature, mlp)

        # CM_DepthNet shares its reduction between depth and appearance. Feed
        # detached pixels to the original depth net, then replay just the
        # appearance path with the same weights and private BN buffers. Only
        # the first call updates running stats. The context MLP has dropout=0.
        net = self.depth_net
        _, depth = net(feature.detach(), mlp)

        def replay(module, x):
            buffers = {key: value.clone() for key, value in module.named_buffers()}
            return torch.func.functional_call(module, buffers, (x,))

        b, n, _, h, w = feature.shape
        reduced = replay(net.reduce_conv, feature.flatten(0, 1))
        calibration = replay(net.bn, mlp.flatten(0, 1))
        se = net.context_mlp(calibration)[..., None, None]
        context = net.context_conv(net.context_se(reduced, se))
        return context.view(b, n, net.context_channels, h, w), depth

    def encode_group(self, rgb, k, pose, projection):
        b, n = rgb.shape[:2]
        if self.backbone_mode == 'frozen':
            with torch.no_grad():
                pyramid = self.img_backbone(self.normalize(rgb))
        else:
            pyramid = self.img_backbone(self.normalize(rgb))
        feature = self.img_neck(pyramid[2:])
        del pyramid
        params = camera_params(k, pose)
        context, depth = self.depth_context(feature.reshape(b, n, *feature.shape[1:]),
                                            self.depth_net.get_mlp_input(*params))
        return projection(context, depth, k, pose), (context, depth, params)

    def encode_sweep(self, front, images, intrinsic, extrinsic, return_depth=False):
        a, high = self.encode_group(front, intrinsic[:, :1], extrinsic[:, :1], self.front_projection)
        b, low = self.encode_group(images, intrinsic[:, 1:], extrinsic[:, 1:], self.forward_projection)
        bev = a + b + backward_bev(self.backward_projection, (high, low))
        if not return_depth:
            return bev
        # Only the auxiliary BCE reads this tensor. Keep V4's exact targets and
        # counts per camera. Both BEV paths above have already used all 32x88 rays.
        prob = high[1].reshape(len(front), 1, 118, 16, 2, 44, 2).mean((4, 6))
        return bev, torch.cat((prob, low[1]), 1)

    def encode_bev(self, features, return_depth=False):
        front, images = features['front'], features['images']
        if (front.dtype != torch.uint8 or images.dtype != torch.uint8
                or front.shape[1:] != (4, 1, 3, 512, 1408) or images.shape[1:] != (4, 7, 3, 256, 704)):
            raise ValueError('Expected four mixed-resolution sweeps of RGB uint8')

        def sweep(t):
            return self.encode_sweep(front[:, t], images[:, t], features['intrinsics'][:, t],
                                     features['camera_to_ego'][:, t], return_depth=t == 3)

        current, depth = sweep(3)
        with torch.no_grad():
            previous = [sweep(t) for t in range(3)]
        history, masks = [], []
        drop = torch.rand(len(current), 1, 1, 1, device=current.device) < .25 if self.training else None
        for t, old in enumerate(previous):
            aligned, mask = align_history(old, features['ego_to_current'][:, t])
            if drop is not None:
                aligned = torch.where(drop, current.detach(), aligned)
                mask = torch.where(drop, torch.ones_like(mask), mask)
            history.append(aligned)
            masks.append(mask)
        fused = current + self.temporal(torch.cat([current, *history, *masks], 1))
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(fused))
        axis = torch.arange(128, device=bev.device, dtype=bev.dtype)
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        xy = torch.stack((x, y), 0)[None].expand(len(bev), -1, -1, -1)/64-127/128
        result = self.position(torch.cat((bev, xy), 1))
        return (result, depth) if return_depth else result
