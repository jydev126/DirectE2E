"""Pure-visual NAVSIM V2-A; auxiliary heads are physically absent in the Agent."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from mmcv import Config
from mmdet3d.models import build_backbone, build_head, build_neck
from .fbbev.view_transformation.navsim_projection import NativeLSS, align_history
from .fbbev.view_transformation.fb_mmp_projection import DepthAwareBackwardProjection
from .fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A
from .fbbev.aux_heads.navsim_aux_heads import NavsimAuxHeads, conv


class NavsimPlannerV2A(nn.Module):
    def __init__(self, visual_config, anchors_64_disp, auxiliary=True, enable_momentum=False, scoring_mode='expected_pdms', num_quality=None):
        super().__init__()
        if enable_momentum:
            raise ValueError('Official single-token evaluation must be stateless')
        path = Path(visual_config)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2]/path
        cfg = Config.fromfile(str(path)); spec = cfg.model
        if cfg.arch_version != 'v2a' or not cfg.align_prev_bev:
            raise ValueError('Expected aligned V2-A configuration')
        self.detach_history = bool(cfg.get('detach_history', False))
        self.img_backbone = build_backbone(dict(spec.img_backbone, init_cfg=None))
        self.img_neck = build_neck(spec.img_neck)
        self.depth_net = build_head(spec.depth_net)
        self.forward_projection = NativeLSS()
        self.backward_projection = DepthAwareBackwardProjection()
        self.temporal = nn.Sequential(conv(323, 128), conv(128, 80))
        self.img_bev_encoder_backbone = build_backbone(spec.img_bev_encoder_backbone)
        self.img_bev_encoder_neck = build_neck(spec.img_bev_encoder_neck)
        self.position = nn.Sequential(conv(258, 256), nn.Conv2d(256, 256, 1))
        nq = int(cfg.get('num_quality', 5)) if num_quality is None else int(num_quality)
        self.planner_head = NavsimMMPHeadV2A(anchors_64_disp, scoring_mode=scoring_mode, num_quality=nq)
        if auxiliary and cfg.get('use_aux_heads', True):
            self.aux_heads = NavsimAuxHeads()
        self.register_buffer('image_mean', torch.tensor(cfg.normalize_cfg.mean).reshape(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor(cfg.normalize_cfg.std).reshape(1, 3, 1, 1))

    def load_nuimages(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        state = {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}
        if len(state) != 318:
            raise ValueError(f'Expected 318 nuImages backbone entries, got {len(state)}')
        self.img_backbone.load_state_dict(state, strict=True)
        return dict(backbone_entries=len(state), initialization='nuImages 2D only')

    def encode_sweep(self, images, intrinsic, extrinsic, return_depth=False):
        b, n = images.shape[:2]
        image = images.flatten(0, 1).flip(1).float()
        image = (image-self.image_mean)/self.image_std
        feature = self.img_neck(self.img_backbone(image))
        feature = feature.reshape(b, n, *feature.shape[1:])
        eye = torch.eye(3, device=intrinsic.device, dtype=intrinsic.dtype)
        params = (extrinsic[..., :3, :3], extrinsic[..., :3, 3], intrinsic,
                  eye.expand(b, n, 3, 3), intrinsic.new_zeros(b, n, 3), eye.expand(b, 3, 3))
        context, depth = self.depth_net(feature, self.depth_net.get_mlp_input(*params))
        bev = self.forward_projection(context, depth, intrinsic, extrinsic)+self.backward_projection(context, depth, params)
        return (bev, depth) if return_depth else bev

    def compute_depth_loss(self, gt_depth, depth_preds):
        """Block-level LiDAR depth BCE, identical to the nuScenes DirectE2E depth supervision."""
        d_min, _, d_step = self.depth_net.grid_config['depth']
        d_bins = int(self.depth_net.depth_channels)
        idx = (gt_depth.float()-(float(d_min)-float(d_step)))/float(d_step)
        idx = torch.where((gt_depth > 0.0) & (idx < d_bins+1) & (idx >= 1.0), idx, torch.zeros_like(idx)).long()
        target = F.one_hot(idx, num_classes=d_bins+1).reshape(-1, d_bins+1)[:, 1:].float()
        preds = depth_preds.permute(0, 1, 3, 4, 2).contiguous().reshape(-1, d_bins).float()
        fg_mask = target.max(dim=1).values > 0.0
        if not fg_mask.any():
            return depth_preds.sum()*0.0
        loss = F.binary_cross_entropy(preds[fg_mask].clamp(1e-6, 1.0-1e-6), target[fg_mask],
                                      reduction='none').sum()/fg_mask.sum().clamp_min(1.0)
        return float(self.depth_net.loss_depth_weight)*loss

    def encode_bev(self, features, return_depth=False):
        images = features['images']
        if images.dtype != torch.uint8 or tuple(images.shape[1:]) != (4, 8, 3, 256, 704):
            raise ValueError('Expected B x 4 x 8 x 3 x 256 x 704 RGB uint8')
        current, current_depth = self.encode_sweep(images[:, 3], features['intrinsics'][:, 3],
                                                   features['camera_to_ego'][:, 3], return_depth=True)
        hist_sweeps = []
        for t in range(3):
            if self.detach_history:
                with torch.no_grad():
                    hist_sweeps.append(self.encode_sweep(images[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t]))
            else:
                hist_sweeps.append(self.encode_sweep(images[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t]))
        history, masks = [], []
        drop = torch.rand(current.size(0), 1, 1, 1, device=current.device) < .25 if self.training else None
        for t in range(3):
            aligned, mask = align_history(hist_sweeps[t], features['ego_to_current'][:, t])
            if drop is not None:
                aligned = torch.where(drop, current.detach(), aligned)
                mask = torch.where(drop, torch.ones_like(mask), mask)
            history.append(aligned); masks.append(mask)
        fused = current+self.temporal(torch.cat([current, *history, *masks], 1))
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(fused))
        y, x = torch.meshgrid(torch.arange(128, device=bev.device, dtype=bev.dtype),
                              torch.arange(128, device=bev.device, dtype=bev.dtype), indexing='ij')
        xy = torch.stack((x, y), 0)[None].expand(bev.size(0), -1, -1, -1)/64-127/128
        out_bev = self.position(torch.cat((bev, xy), 1))
        return (out_bev, current_depth) if return_depth else out_bev

    def forward(self, features, return_details=False, probe=False):
        bev, depth = self.encode_bev(features, return_depth=True)
        output = self.planner_head(bev, features['ego_status'], features['command'])
        if (self.training or probe) and hasattr(self, 'aux_heads'):
            output['aux'] = self.aux_heads(bev)
        elif probe and not hasattr(self, 'aux_heads'):
            raise RuntimeError('Auxiliary heads are absent or pruned')
        if return_details:
            output['bev'] = bev
            output['depth'] = depth
            return output
        return output['poses']
