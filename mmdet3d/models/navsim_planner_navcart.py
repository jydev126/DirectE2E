"""V4L-Navcart: one stride-16 pyramid, depth head and frustum per sweep."""
import torch
from .navsim_planner_v4l import NavsimPlannerV4L, SplitBatchNorm2d, align_history_v4l, camera_params


class Navcart(NavsimPlannerV4L):
    def __init__(self, cfg, controls):
        hw = tuple(cfg['v4l']['input_hw'])
        assert hw == (560, 960)
        # Keep the running V4-L source (including its training hash) immutable.
        super().__init__(dict(cfg, v4l=dict(cfg['v4l'], front_hw=hw, other_hw=hw)), controls)
        self.cfg, self.hw = cfg, hw
        self.projection = self.front_projection
        del self.front_projection, self.other_projection, self.front_hw, self.other_hw
        self.img_neck.lateral_convs[0].requires_grad_(True)  # C4 now, not discarded C3
        for name, layer in list(self.depth_net.named_modules()):
            if isinstance(layer, SplitBatchNorm2d):
                self.depth_net.set_submodule(name, layer.front)
        self._split_bns = []

    def vision(self, rgb, c, d):
        return self._depth_context_branch(self._encode_visual(rgb), c, d, None)

    def encode_sweep(self, rgb, k, ext):
        context, depth = self.vision(rgb, *self._joint_camera_se(k, ext))
        lifted = self.projection(context, depth, k, ext)
        rev = self.backward_projection(((context, depth, camera_params(k, ext)),))
        return lifted + rev, depth

    def encode_bev(self, features, return_depth=False):
        x = features['images']
        assert x.dtype == torch.uint8 and x.shape[1:] == (4, 8, 3, *self.hw)

        def sweep(t):
            return self.encode_sweep(x[:, t], features['intrinsics'][:, t], features['camera_to_ego'][:, t])

        current, depth = sweep(3)
        assert self.detach_history
        with torch.no_grad():
            previous = [sweep(t)[0] for t in range(3)]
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
        return (result, (depth[:, :1], depth[:, 1:])) if return_depth else result
