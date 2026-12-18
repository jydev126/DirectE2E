"""V4-L: Production-oriented high-res (1280x736 front + 640x368 surround) & large-BEV (304x208 @ 0.5m) planner."""
import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from mmcv import Config

from . import build_backbone, build_head, build_neck
from .navsim_planner_v4a import SplitBatchNorm2d, _replace_depth_bn2d, camera_params
from .fbbev.view_transformation.fb_mmp_projection import project_points
from .fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A
from .fbbev.planner_head.navsim_v4_planner_head import V4PlannerHead, ControlLayer, energy
from .fbbev.planner_head.navsim_v3_planner_head import PhysicalScorer
from .fbbev.aux_heads.navsim_aux_heads import conv

# BEV geometry: x in [-52, 100) m (304 cells), y in [-52, 52) m (208 cells), 0.5 m resolution.
# Tensor layout follows project convention: [B, C, Y(208), X(304)].
X_MIN, X_MAX = -52.0, 100.0
Y_MIN, Y_MAX = -52.0, 52.0
Z_MIN, Z_MAX = -5.0, 3.0
BEV_RES = 0.5
BEV_W = 304  # X axis
BEV_H = 208  # Y axis
GLOBAL_H = 13  # 208 // 16
GLOBAL_W = 19  # 304 // 16

# LID depth discretization: 128 bins covering [1.0, 108.0) m.
D_MIN, D_MAX, D_BINS = 1.0, 108.0, 128


def lid_bin_edges(d_min=D_MIN, d_max=D_MAX, n_bins=D_BINS, device=None, dtype=torch.float32):
    """Return n_bins + 1 monotonic LID bin edges from d_min to d_max."""
    i = torch.arange(n_bins + 1, device=device, dtype=dtype)
    return d_min + (d_max - d_min) / (n_bins * (n_bins + 1)) * i * (i + 1)


def lid_bin_centers(d_min=D_MIN, d_max=D_MAX, n_bins=D_BINS, device=None, dtype=torch.float32):
    """Return n_bins LID bin center depths."""
    edges = lid_bin_edges(d_min, d_max, n_bins, device=device, dtype=dtype)
    return 0.5 * (edges[:-1] + edges[1:])


def depth_to_lid_index(depth, d_min=D_MIN, d_max=D_MAX, n_bins=D_BINS):
    """Continuous bin index in [0, n_bins) for metric depth via exact inverse of LID."""
    norm = ((depth - d_min) / (d_max - d_min)).clamp_min(0.0)
    # Solve i*(i+1) = norm * n_bins * (n_bins + 1) -> i = (-1 + sqrt(1 + 4*c)) / 2
    c = norm * (n_bins * (n_bins + 1))
    return 0.5 * (-1.0 + torch.sqrt(1.0 + 4.0 * c))


def bev_grid_v4l(points):
    """Map ego-frame (x, y) meters to grid_sample normalized coords in [-1, 1] for [Y=208, X=304]."""
    origin = points.new_tensor([X_MIN, Y_MIN])
    span = points.new_tensor([X_MAX - X_MIN, Y_MAX - Y_MIN])
    return (points - origin) / span * 2.0 - 1.0


def sample_bev_v4l(bev, points):
    """Bilinearly sample [B, C, 208, 304] BEV features at ego-frame (x, y) points."""
    b = bev.shape[0]
    sampled = F.grid_sample(
        bev, bev_grid_v4l(points).reshape(b, -1, 1, 2),
        mode='bilinear', padding_mode='zeros', align_corners=False,
    )
    return sampled[:, :, :, 0].transpose(1, 2).reshape(*points.shape[:-1], bev.shape[1])


class LSSV4L(nn.Module):
    """Native PyTorch LSS projection for arbitrary input (H, W) with LID depth bins onto 208x304 BEV."""

    def __init__(self, input_hw, downsample=16):
        super().__init__()
        h_in, w_in = input_hw
        self.feat_h = h_in // downsample
        self.feat_w = w_in // downsample
        d = lid_bin_centers(D_MIN, D_MAX, D_BINS)
        y = torch.arange(self.feat_h, dtype=torch.float32) * downsample + (downsample - 1) * 0.5
        x = torch.arange(self.feat_w, dtype=torch.float32) * downsample + (downsample - 1) * 0.5
        dd, yy, xx = torch.meshgrid(d, y, x, indexing='ij')
        self.register_buffer('frustum', torch.stack((xx * dd, yy * dd, dd), -1))

    def coordinates(self, intrinsic, camera_to_ego):
        b, n = intrinsic.shape[:2]
        dtype = torch.float64 if b * n == 1 else intrinsic.dtype
        rays = self.frustum.to(dtype).reshape(1, -1, 3).expand(b * n, -1, -1)
        r = camera_to_ego[..., :3, :3].reshape(-1, 3, 3).to(dtype)
        t = camera_to_ego[..., :3, 3].reshape(-1, 1, 3).to(dtype)
        k = intrinsic.reshape(-1, 3, 3).to(dtype)
        fx, skew, cx = k[:, 0].unbind(-1)
        fy, cy = k[:, 1, 1], k[:, 1, 2]
        zero = torch.zeros_like(fx)
        inv = torch.stack((
            1.0 / fx, -skew / (fx * fy), (skew * cy / fy - cx) / fx,
            zero, 1.0 / fy, -cy / fy,
            zero, zero, torch.ones_like(fx),
        ), -1)
        xyz = torch.bmm(torch.bmm(r, inv.view(-1, 3, 3)), rays.transpose(1, 2)).transpose(1, 2) + t
        return xyz.to(intrinsic.dtype).reshape(b, n, D_BINS, self.feat_h, self.feat_w, 3)

    def forward(self, context, depth, intrinsic, camera_to_ego):
        b, n, c, h, w = context.shape
        with torch.amp.autocast(device_type=context.device.type, enabled=False):
            xyz = self.coordinates(intrinsic, camera_to_ego)
        ix = torch.floor((xyz[..., 0] - X_MIN) / BEV_RES).long()
        iy = torch.floor((xyz[..., 1] - Y_MIN) / BEV_RES).long()
        valid = (
            (ix >= 0) & (ix < BEV_W)
            & (iy >= 0) & (iy < BEV_H)
            & (xyz[..., 2] >= Z_MIN) & (xyz[..., 2] < Z_MAX)
        )
        outputs = []
        pixel_base = torch.arange(h * w, device=context.device).expand(D_BINS, -1).reshape(-1)
        for batch in range(b):
            out = context.new_zeros(BEV_H * BEV_W, c, dtype=torch.float32)
            for camera in range(n):
                mask = valid[batch, camera].flatten()
                if not mask.any():
                    continue
                index = (iy[batch, camera] * BEV_W + ix[batch, camera]).flatten()[mask]
                pixel = pixel_base[mask]
                feature = context[batch, camera].flatten(1).T[pixel]
                weighted = feature.float() * depth[batch, camera].float().flatten()[mask, None]
                out = out.index_add(0, index, weighted)
            outputs.append(out.T.reshape(c, BEV_H, BEV_W))
        return torch.stack(outputs)


class BackwardProjectionV4L(nn.Module):
    """Depth-aware backward projection on 104x152 (1.0m) grid, upsampled to 208x304."""

    def __init__(self, channels=80):
        super().__init__()
        # 1.0 m grid centers covering x in [-52, 100) (152) and y in [-52, 52) (104)
        yy, xx, zz = torch.meshgrid(
            torch.arange(BEV_H // 2, dtype=torch.float32) + Y_MIN + 0.5,
            torch.arange(BEV_W // 2, dtype=torch.float32) + X_MIN + 0.5,
            torch.tensor([-1.5, -0.5, 0.5, 1.5]),
            indexing='ij',
        )
        self.register_buffer('points', torch.stack((xx, yy, zz), -1))
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def sample_group(self, context, depth, params):
        b, n, c, h, w = context.shape
        with torch.amp.autocast(device_type=context.device.type, enabled=False):
            uv, d = project_points(self.points, params)
        context, depth = context.float(), depth.float()
        size = uv.new_tensor([w * 16.0, h * 16.0])
        grid = ((uv + 0.5) / size * 2.0 - 1.0).reshape(b * n, -1, 1, 2)
        sampled = F.grid_sample(context.flatten(0, 1), grid, align_corners=False)
        probs = F.grid_sample(depth.flatten(0, 1), grid, align_corners=False)[..., 0]
        # Continuous LID bin index centered at bin midpoints (i + 0.5 -> subtract 0.5)
        index = (depth_to_lid_index(d) - 0.5).clamp(0.0, D_BINS - 1.0).reshape(b * n, 1, -1)
        lo = index.floor().long().clamp(0, D_BINS - 1)
        hi = (lo + 1).clamp_max(D_BINS - 1)
        frac = index - lo.to(index.dtype)
        p = probs.gather(1, lo) * (1.0 - frac) + probs.gather(1, hi) * frac
        valid = (d >= D_MIN) & (d < D_MAX) & ((uv >= 0.0) & (uv <= size - 1.0)).all(-1)
        shape = self.points.shape[:-1]
        weights = p.reshape(b, n, 1, *shape) * valid.reshape(b, n, 1, *shape)
        return sampled.reshape(b, n, c, *shape), weights

    def forward(self, groups):
        features, weights = zip(*(self.sample_group(*group) for group in groups))
        f, w = torch.cat(features, 1), torch.cat(weights, 1)
        bev = (f * w).sum((1, 5)) / (w.sum((1, 5)) + 1e-6)
        return self.alpha * F.interpolate(self.refine(bev), size=(BEV_H, BEV_W), mode='bilinear', align_corners=False)


def align_history_v4l(bev, ego_to_current):
    """Warp previous [B, C, 208, 304] BEV into current ego frame."""
    y, x = torch.meshgrid(
        torch.arange(BEV_H, device=bev.device, dtype=bev.dtype) * BEV_RES + (Y_MIN + 0.5 * BEV_RES),
        torch.arange(BEV_W, device=bev.device, dtype=bev.dtype) * BEV_RES + (X_MIN + 0.5 * BEV_RES),
        indexing='ij',
    )
    current = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), -1)
    previous = torch.bmm(
        torch.linalg.inv(ego_to_current.float()).to(bev.dtype),
        current.reshape(1, -1, 4).expand(bev.size(0), -1, -1).transpose(1, 2),
    ).transpose(1, 2)
    grid = bev_grid_v4l(previous[..., :2]).reshape(-1, BEV_H, BEV_W, 2)
    mask = (grid.abs() <= 1.0).all(-1)[:, None].to(bev)
    return F.grid_sample(bev, grid, mode='bilinear', padding_mode='zeros', align_corners=False), mask


class TemporalFusionV4L(nn.Module):
    """Temporal fusion with expanded 9x9 receptive field via DWConv 5x5 residual."""

    def __init__(self, in_channels=323, mid_channels=128, out_channels=80):
        super().__init__()
        self.in_conv = conv(in_channels, mid_channels)
        self.dw_block = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 5, padding=2, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
        )
        self.act = nn.ReLU(inplace=True)
        self.out_conv = conv(mid_channels, out_channels)

    def forward(self, x):
        h = self.in_conv(x)
        h = self.act(h + self.dw_block(h))
        return self.out_conv(h)


class ControlLayerV4L(ControlLayer):
    """ControlLayer using V4-L large-BEV coordinate sampler."""

    def forward(self, q, poses, bev, glob, ego):
        b, k = q.shape[:2]
        offsets = self.offset(q).reshape(b, k, 8, 9, 2).tanh() * q.new_tensor([3.0, 2.0])
        dx, dy = (offsets + self.base_offsets).unbind(-1)
        yaw = poses[..., 2, None]
        c, s = yaw.cos(), yaw.sin()
        grid = poses[..., None, :2] + torch.stack([dx * c - dy * s, dx * s + dy * c], -1)
        weights = self.weights(q).reshape(b, k, 8, 9).softmax(-1)
        local = (sample_bev_v4l(bev, grid) * weights[..., None]).sum(-2)
        local = self.local_embed(self.local_reduce(local).flatten(2))
        context = self.cross_kv_norm(glob)
        scene = self.cross(self.cross_q_norm(q), context, context, need_weights=False)[0]
        q = self.norms[0](q)
        for norm, gate, value in zip(self.norms[1:], self.gates, (local, scene, ego[:, None])):
            value = norm(value)
            q = q + gate(value).sigmoid() * value
        h = self.self_norm(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        q = q + self.ffn(self.ffn_norm(q))
        return q, self.control(q).reshape(b, k, 8, 2)


class PhysicalScorerV4L(PhysicalScorer):
    """PhysicalScorer adapted to 208x304 BEV and 13x19 (247) global tokens."""

    def __init__(self):
        super().__init__()
        # Physical normalized coordinates for 13 (Y) x 19 (X) global tokens
        ys = (torch.arange(GLOBAL_H, dtype=torch.float32) + 0.5) / GLOBAL_H * (Y_MAX - Y_MIN) + Y_MIN
        xs = (torch.arange(GLOBAL_W, dtype=torch.float32) + 0.5) / GLOBAL_W * (X_MAX - X_MIN) + X_MIN
        yy, xx = torch.meshgrid(ys / 52.0, xs / 100.0, indexing='ij')
        self.register_buffer('coords', torch.stack((xx, yy), -1).reshape(GLOBAL_H * GLOBAL_W, 2))

    def forward(self, bev, poses, ego, command):
        poses = poses.detach().float()
        yaw = poses[..., 2:3]
        cs, sn = yaw.cos(), yaw.sin()
        query = self.trajectory(torch.cat((poses[..., :2] / 50.0, sn, cs), -1).flatten(2))
        x, y = self.offsets.unbind(-1)
        grid = poses[..., None, :2] + torch.stack((x * cs - y * sn, x * sn + y * cs), -1)
        local = self.local_embed(self.local_reduce(sample_bev_v4l(bev, grid)).flatten(2))
        q = query + local + self.ego_embed(ego)[:, None]
        glob = F.adaptive_avg_pool2d(bev, (GLOBAL_H, GLOBAL_W)).flatten(2).transpose(1, 2)
        context = self.global_embed(glob) + self.global_position(self.coords)[None]
        for block in self.blocks:
            q = block(q, context)
        q = self.out_ln(q)
        features = torch.cat((q, local), -1)
        safe = torch.cat([head(features) for head in self.safety], -1)
        null = torch.zeros_like(command[:, :1])
        if self.training:
            null = (torch.rand_like(null) < 0.4).to(command)
        cond = self.command_embed(torch.cat((command * (1.0 - null), null), -1))[:, None]
        im = self.im(q + self.command_gate(cond).sigmoid() * cond).squeeze(-1)
        return safe, im


class V4LPlannerHead(V4PlannerHead):
    """V4PlannerHead adapted to 208x304 BEV with 16x global downsampling (13x19 = 247 tokens)."""

    def __init__(self, generator, controls, energy_cfg, use_truncated_diffusion=False):
        super().__init__(generator, controls, energy_cfg, use_truncated_diffusion)
        self.scorer = PhysicalScorerV4L()
        # Replace 8x downsample with 16x downsample: 208x304 -> 13x19 (247 tokens)
        self.global_downsample = nn.Sequential(
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.ModuleList(
            ControlLayerV4L(layer, self.scorer.offsets) for layer in generator.layers
        )


class NavsimPlannerV4L(nn.Module):
    """V4-L end-to-end planner: 1280x736 front + 640x368 surround, 304x208 @ 0.5m BEV, LID-128 depth."""

    def __init__(self, cfg, controls):
        super().__init__()
        self.cfg = cfg
        spec = cfg['model']
        v4l = cfg['v4l']
        self.front_hw = tuple(v4l['front_hw'])
        self.other_hw = tuple(v4l['other_hw'])
        self.detach_history = bool(cfg.get('detach_history', True))

        self.img_backbone = build_backbone(dict(spec['img_backbone'], init_cfg=None))
        self.img_neck = build_neck(spec['img_neck'])
        # C3 lateral is downstream of the only output (C4) and receives no loss.
        self.img_neck.lateral_convs[0].requires_grad_(False)
        self.depth_net = build_head(spec['depth_net'])
        self._split_bns = _replace_depth_bn2d(self.depth_net)

        self.front_projection = LSSV4L(self.front_hw, downsample=16)
        self.other_projection = LSSV4L(self.other_hw, downsample=16)
        self.backward_projection = BackwardProjectionV4L(channels=spec['depth_net']['context_channels'])

        self.temporal = TemporalFusionV4L(in_channels=323, mid_channels=128, out_channels=80)
        self.img_bev_encoder_backbone = build_backbone(spec['img_bev_encoder_backbone'])
        self.img_bev_encoder_neck = build_neck(spec['img_bev_encoder_neck'])
        self.position = nn.Sequential(conv(258, 256), nn.Conv2d(256, 256, 1))

        generator = NavsimMMPHeadV2A(torch.zeros_like(controls), scoring_mode='expected_pdms', num_quality=5)
        self.planner_head = V4LPlannerHead(
            generator, controls, cfg['energy'], cfg.get('use_truncated_diffusion', False),
        )

        self.register_buffer('image_mean', torch.tensor(cfg['normalize_cfg']['mean']).reshape(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor(cfg['normalize_cfg']['std']).reshape(1, 3, 1, 1))

        # Precompute physical normalized BEV coordinate grid [1, 2, 208, 304]
        ys = torch.arange(BEV_H, dtype=torch.float32) * BEV_RES + (Y_MIN + 0.5 * BEV_RES)
        xs = torch.arange(BEV_W, dtype=torch.float32) * BEV_RES + (X_MIN + 0.5 * BEV_RES)
        yy, xx = torch.meshgrid(ys / 52.0, xs / 100.0, indexing='ij')
        self.register_buffer('bev_pos_xy', torch.stack((xx, yy), 0)[None])

    def load_nuimages(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        state = {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}
        if len(state) != 318:
            raise ValueError(f'Expected 318 nuImages backbone entries, got {len(state)}')
        self.img_backbone.load_state_dict(state, strict=True)
        return dict(backbone_entries=len(state), initialization='nuImages 2D only')

    def _set_depth_bn_branch(self, branch):
        for bn in self._split_bns:
            bn.branch = branch

    def _encode_visual(self, rgb):
        b, n = rgb.shape[:2]
        # Match V4 ResNet nuImages BGR channel order & normalization
        image = rgb.flatten(0, 1).flip(1).float()
        image = (image - self.image_mean) / self.image_std
        pyramid = self.img_backbone(image)
        feature = self.img_neck(pyramid)
        if isinstance(feature, (list, tuple)):
            feature = feature[0]
        return feature.reshape(b, n, *feature.shape[1:])

    def _joint_camera_se(self, intrinsic, extrinsic):
        net = self.depth_net
        b, n = intrinsic.shape[:2]
        params = camera_params(intrinsic, extrinsic)
        mlp_input = net.get_mlp_input(*params)
        calibration = net.bn(mlp_input.reshape(b * n, -1))
        context_se = net.context_mlp(calibration).view(b, n, -1, 1, 1)
        depth_se = net.depth_mlp(calibration).view(b, n, -1, 1, 1)
        return context_se, depth_se

    def _depth_context_branch(self, feature, context_se, depth_se, branch):
        net = self.depth_net
        b, n, c, h, w = feature.shape
        x = feature.to(torch.float32).reshape(b * n, c, h, w)
        c_se = context_se.reshape(b * n, -1, 1, 1)
        d_se = depth_se.reshape(b * n, -1, 1, 1)
        self._set_depth_bn_branch(branch)
        reduced = net.reduce_conv(x)
        context = net.context_conv(net.context_se(reduced, c_se))
        depth = net.depth_conv(net.depth_se(reduced, d_se)).softmax(dim=1)
        return context.view(b, n, net.context_channels, h, w), depth.view(b, n, net.depth_channels, h, w)

    def encode_sweep(self, front, images, intrinsic, extrinsic, return_depth=False):
        context_se, depth_se = self._joint_camera_se(intrinsic, extrinsic)

        front_feat = self._encode_visual(front)
        front_ctx, front_depth = self._depth_context_branch(front_feat, context_se[:, :1], depth_se[:, :1], 'front')
        del front_feat
        front_params = camera_params(intrinsic[:, :1], extrinsic[:, :1])
        a = self.front_projection(front_ctx, front_depth, intrinsic[:, :1], extrinsic[:, :1])

        other_feat = self._encode_visual(images)
        other_ctx, other_depth = self._depth_context_branch(other_feat, context_se[:, 1:], depth_se[:, 1:], 'other')
        del other_feat
        other_params = camera_params(intrinsic[:, 1:], extrinsic[:, 1:])
        b = self.other_projection(other_ctx, other_depth, intrinsic[:, 1:], extrinsic[:, 1:])

        bev = a + b + self.backward_projection(
            ((front_ctx, front_depth, front_params), (other_ctx, other_depth, other_params)),
        )
        if not return_depth:
            return bev
        return bev, (front_depth, other_depth)

    def compute_depth_loss(self, gt_depth_front, gt_depth_other, depth_preds):
        """LID block-level LiDAR depth BCE for front (46x80) and surround (23x40)."""
        front_depth, other_depth = depth_preds

        def _branch_loss(gt, pred, max_d):
            valid = (gt >= D_MIN) & (gt < max_d)
            if not valid.any():
                return pred.sum() * 0.0, 0
            idx = depth_to_lid_index(gt.float()).floor().long().clamp(0, D_BINS - 1)
            # Shift by +1 so 0 is background
            cls = torch.where(valid, idx + 1, torch.zeros_like(idx))
            target = F.one_hot(cls, num_classes=D_BINS + 1).reshape(-1, D_BINS + 1)[:, 1:].float()
            p = pred.permute(0, 1, 3, 4, 2).contiguous().reshape(-1, D_BINS).float()
            fg = target.max(dim=1).values > 0.0
            loss_sum = F.binary_cross_entropy(p[fg].clamp(1e-6, 1.0 - 1e-6), target[fg], reduction='none').sum()
            return loss_sum, int(fg.sum().item())

        # Front supervises up to D_MAX (108m); surround supervises up to 60m
        f_sum, f_cnt = _branch_loss(gt_depth_front, front_depth, D_MAX)
        o_sum, o_cnt = _branch_loss(gt_depth_other, other_depth, 60.0)
        total_cnt = max(f_cnt + o_cnt, 1)
        return float(self.depth_net.loss_depth_weight) * (f_sum + o_sum) / total_cnt

    def encode_bev(self, features, return_depth=False):
        front, images = features['front'], features['images']
        if (
            front.dtype != torch.uint8 or images.dtype != torch.uint8
            or tuple(front.shape[1:]) != (4, 1, 3, *self.front_hw)
            or tuple(images.shape[1:]) != (4, 7, 3, *self.other_hw)
        ):
            raise ValueError(
                f'Expected front (4,1,3,{self.front_hw}) and images (4,7,3,{self.other_hw}) uint8, '
                f'got {tuple(front.shape[1:])} and {tuple(images.shape[1:])}'
            )

        def sweep(t):
            return self.encode_sweep(
                front[:, t], images[:, t],
                features['intrinsics'][:, t], features['camera_to_ego'][:, t],
                return_depth=(t == 3),
            )

        current, depth = sweep(3)
        if self.detach_history:
            with torch.no_grad():
                previous = [sweep(t) for t in range(3)]
        else:
            previous = [sweep(t) for t in range(3)]

        history, masks = [], []
        drop = torch.rand(len(current), 1, 1, 1, device=current.device) < 0.25 if self.training else None
        for t, old in enumerate(previous):
            with torch.amp.autocast(device_type=old.device.type, enabled=False):
                aligned, mask = align_history_v4l(old.float(), features['ego_to_current'][:, t])
            if drop is not None:
                aligned = torch.where(drop, current.detach(), aligned)
                mask = torch.where(drop, torch.ones_like(mask), mask)
            history.append(aligned)
            masks.append(mask)

        fused = current + self.temporal(torch.cat([current, *history, *masks], 1))
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(fused))
        xy = self.bev_pos_xy.to(device=bev.device, dtype=bev.dtype).expand(len(bev), -1, -1, -1)
        result = self.position(torch.cat((bev, xy), 1))
        return (result, depth) if return_depth else result

    def forward(self, features, return_details=False):
        bev, depth = self.encode_bev(features, return_depth=True)
        with torch.amp.autocast(device_type=bev.device.type, enabled=False):
            output = self.planner_head(bev.float(), features['ego_status'], features['command'])
        if return_details:
            output['bev'] = bev
            output['depth'] = depth
            return output
        return output['poses']
