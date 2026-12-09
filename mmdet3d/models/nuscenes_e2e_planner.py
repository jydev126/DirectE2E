"""Minimal nuScenes E2E planner directly reusing verified V2-A modules (independent base config)."""
from pathlib import Path
import torch
from torch import nn
from mmcv import Config

from mmdet3d.models import build_backbone, build_head, build_neck
from .fbbev.aux_heads.navsim_aux_heads import NavsimAuxHeads, conv
from .fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A
from .fbbev.view_transformation.fb_mmp_projection import DepthAwareBackwardProjection
from .fbbev.view_transformation.navsim_projection import NativeLSS, align_history


class NuScenesE2EPlanner(nn.Module):
    """Exact V2-A architecture adapted minimally to nuScenes (6 cams, 6 steps / 3s, 3 commands)."""

    def __init__(self, config_path, anchors_64_disp, auxiliary=True, scoring_mode=None):
        super().__init__()
        path = Path(config_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        cfg = Config.fromfile(str(path))
        spec = cfg.model
        self.num_cameras = len(cfg.cameras)
        self.history_frames = int(cfg.history_frames)
        mode = scoring_mode or cfg.get('scoring_mode', 'calibrated_pdms')

        self.img_backbone = build_backbone(dict(spec.img_backbone, init_cfg=None))
        self.img_neck = build_neck(spec.img_neck)
        self.depth_net = build_head(spec.depth_net)
        self.forward_projection = NativeLSS()
        self.backward_projection = DepthAwareBackwardProjection()
        self.temporal = nn.Sequential(conv(323, 128), conv(128, 80))
        self.img_bev_encoder_backbone = build_backbone(spec.img_bev_encoder_backbone)
        self.img_bev_encoder_neck = build_neck(spec.img_bev_encoder_neck)
        self.position = nn.Sequential(conv(258, 256), nn.Conv2d(256, 256, 1))
        self.planner_head = NavsimMMPHeadV2A(
            anchors_64_disp,
            scoring_mode=mode,
            command_dim=int(cfg.num_commands),
        )
        if auxiliary:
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

    def encode_sweep(self, images, intrinsic, extrinsic):
        b, n = images.shape[:2]
        image = images.flatten(0, 1).flip(1).float()
        image = (image - self.image_mean) / self.image_std
        feature = self.img_neck(self.img_backbone(image))
        feature = feature.reshape(b, n, *feature.shape[1:])
        eye = torch.eye(3, device=intrinsic.device, dtype=intrinsic.dtype)
        params = (
            extrinsic[..., :3, :3],
            extrinsic[..., :3, 3],
            intrinsic,
            eye.expand(b, n, 3, 3),
            intrinsic.new_zeros(b, n, 3),
            eye.expand(b, 3, 3),
        )
        context, depth = self.depth_net(feature, self.depth_net.get_mlp_input(*params))
        return self.forward_projection(context, depth, intrinsic, extrinsic) + self.backward_projection(
            context, depth, params
        )

    def encode_bev(self, features):
        images = features['images']
        expected = (self.history_frames, self.num_cameras, 3, 256, 704)
        if images.dtype != torch.uint8 or tuple(images.shape[1:]) != expected:
            raise ValueError(f'Expected B x {expected} RGB uint8, got {images.dtype} {tuple(images.shape)}')
        sweeps = [
            self.encode_sweep(images[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t])
            for t in range(self.history_frames)
        ]
        current = sweeps[-1]
        history, masks = [], []
        drop = torch.rand(current.size(0), 1, 1, 1, device=current.device) < 0.25 if self.training else None
        for t in range(self.history_frames - 1):
            aligned, mask = align_history(sweeps[t], features['ego_to_current'][:, t])
            if drop is not None:
                aligned = torch.where(drop, current.detach(), aligned)
                mask = torch.where(drop, torch.ones_like(mask), mask)
            history.append(aligned)
            masks.append(mask)
        fused = current + self.temporal(torch.cat([current, *history, *masks], 1))
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(fused))
        y, x = torch.meshgrid(
            torch.arange(128, device=bev.device, dtype=bev.dtype),
            torch.arange(128, device=bev.device, dtype=bev.dtype),
            indexing='ij',
        )
        xy = torch.stack((x, y), 0)[None].expand(bev.size(0), -1, -1, -1) / 64.0 - 127.0 / 128.0
        return self.position(torch.cat((bev, xy), 1))

    def forward(self, features, return_details=False, probe=False):
        bev = self.encode_bev(features)
        output = self.planner_head(bev, features['ego_status'], features['command'])
        if self.training or probe:
            if not hasattr(self, 'aux_heads'):
                raise RuntimeError('Auxiliary heads were pruned')
            output['aux'] = self.aux_heads(bev)
        if return_details:
            output['bev'] = bev
            return output
        return output['poses']
