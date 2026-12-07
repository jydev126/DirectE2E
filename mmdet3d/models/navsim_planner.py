"""Camera-only NAVSIM v1 planner in the current rear-axle coordinate frame."""

from pathlib import Path

import torch
from mmcv import Config
from torch import nn
from torch.nn import functional as F

from mmdet3d.models import build_backbone, build_head, build_neck
from mmdet3d.models.fbbev.planner_head.naive_planner import MLN


class NavsimPlanner(nn.Module):
    """Encode the four observed sweeps from one scene, oldest first.

    Input images are unnormalized RGB uint8. Intrinsics describe the rectified,
    resized images, camera_to_ego maps optical coordinates to the sweep's rear
    axle, and ego_to_current maps that axle to the last observed rear axle.
    The output consists of eight absolute local poses, spaced 0.5 s apart.
    """

    visual_modules = (
        "img_backbone", "img_neck", "depth_net", "forward_projection",
        "img_bev_encoder_backbone", "img_bev_encoder_neck",
    )

    def __init__(self, visual_config="configs/bev_next/bev_planner.py"):
        super().__init__()
        path = Path(visual_config)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        config = Config.fromfile(str(path))
        spec = config.model
        self.image_size = tuple(spec.forward_projection.input_size)
        self.img_backbone = build_backbone(dict(spec.img_backbone, init_cfg=None))
        self.img_neck = build_neck(spec.img_neck)
        self.depth_net = build_head(spec.depth_net)
        self.forward_projection = build_neck(spec.forward_projection)
        self.img_bev_encoder_backbone = build_backbone(spec.img_bev_encoder_backbone)
        self.img_bev_encoder_neck = build_neck(spec.img_bev_encoder_neck)
        channels = spec.depth_net.context_channels
        self.fuse_sweeps = nn.Sequential(
            nn.Conv2d(4 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        # Preserve the source checkpoint's PIL -> mmcv.imnormalize(to_rgb=True)
        # channel order. That path reverses the RGB array before normalization.
        self.register_buffer("image_mean", torch.tensor(config.normalize_cfg.mean).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(config.normalize_cfg.std).view(1, 3, 1, 1))
        dim = spec.img_bev_encoder_neck.out_channels
        self.plan_query = nn.Embedding(1, dim)
        self.command_conditioning = MLN(4, dim)
        self.status_embedding = nn.Linear(4, dim)
        self.cross_attention = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.plan_decoder = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 8 * 3),
        )

    def load_visual_ema(self, path):
        """Strictly load every tensor of each shared component from a source EMA."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "updates" not in checkpoint or "state_dict" not in checkpoint:
            raise ValueError("Expected a nuScenes EMA checkpoint containing updates and state_dict")
        state = {k.removeprefix("module."): v for k, v in checkpoint["state_dict"].items()}
        counts = {}
        for name in self.visual_modules:
            prefix = name + "."
            values = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            getattr(self, name).load_state_dict(values, strict=True)
            counts[name] = len(values)
        return {"tensors_per_module": counts, "ema_updates": int(checkpoint["updates"]),
                "source_iteration": checkpoint.get("iter")}

    def encode_sweep(self, images, intrinsic, camera_to_ego, ego_to_current):
        batch, cameras, channels, height, width = images.shape
        images = images.reshape(batch * cameras, channels, height, width).flip(1).float()
        images = (images - self.image_mean) / self.image_std
        features = self.img_neck(self.img_backbone(images))
        features = features.reshape(batch, cameras, *features.shape[1:])

        # The history moves in metric 3-D before splatting. This avoids a
        # second resampling of already discretized historical BEV features.
        cam_to_current = torch.bmm(
            ego_to_current[:, None].expand_as(camera_to_ego).reshape(-1, 4, 4),
            camera_to_ego.reshape(-1, 4, 4),
        ).reshape(batch, cameras, 4, 4)
        eye = torch.eye(3, device=intrinsic.device, dtype=intrinsic.dtype)
        post_rot = eye.expand(batch, cameras, 3, 3)
        post_trans = intrinsic.new_zeros(batch, cameras, 3)
        bda = eye.expand(batch, 3, 3)
        projection = (intrinsic, post_rot, post_trans, bda)
        # Depth conditioning describes the sensor rig at the observation time.
        conditioning = self.depth_net.get_mlp_input(
            camera_to_ego[..., :3, :3], camera_to_ego[..., :3, 3], *projection,
        )
        context, depth = self.depth_net(features, conditioning)
        params = (cam_to_current[..., :3, :3], cam_to_current[..., :3, 3], *projection)
        return self.forward_projection(params, context, depth)

    def forward(self, features):
        images = features["images"]
        if images.ndim != 6 or images.shape[1:4] != (4, 8, 3) or images.shape[-2:] != self.image_size:
            raise ValueError(f"Expected B x 4 x 8 x 3 x {self.image_size}, got {tuple(images.shape)}")
        if images.dtype != torch.uint8:
            raise ValueError("Expected RGB uint8 images")
        sweeps = [
            self.encode_sweep(images[:, t], features["intrinsics"][:, t],
                              features["camera_to_ego"][:, t], features["ego_to_current"][:, t])
            for t in range(4)
        ]
        bev = self.fuse_sweeps(torch.cat(sweeps, dim=1))
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
        tokens = bev.flatten(2).transpose(1, 2)
        query = self.command_conditioning(self.plan_query.weight, features["command"])
        query = (query + self.status_embedding(features["ego_status"])).unsqueeze(1)
        attended, _ = self.cross_attention(query, tokens, tokens, need_weights=False)
        deltas = self.plan_decoder((query + attended)[:, 0]).reshape(-1, 8, 3)
        poses = deltas.cumsum(dim=1)
        heading = poses[..., 2]
        return torch.cat([poses[..., :2], torch.atan2(heading.sin(), heading.cos()).unsqueeze(-1)], dim=-1)


def trajectory_loss(prediction, target):
    """L1 on local waypoint positions (m) and shortest angular errors (rad)."""
    if prediction.shape != target.shape or prediction.shape[1:] != (8, 3):
        raise ValueError("Expected matching B x 8 x 3 predicted and expert trajectories")
    xy_loss = F.l1_loss(prediction[..., :2], target[..., :2])
    heading_error = prediction[..., 2] - target[..., 2]
    angular_loss = torch.atan2(heading_error.sin(), heading_error.cos()).abs().mean()
    return xy_loss + angular_loss
