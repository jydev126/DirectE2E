"""DirectE2E V4-B: per-step road physical margin regression + control-space counterfactuals.

Strictly non-destructive extension of V4 (navsim_v4_planner_head.py):
- Zero modifications to V4's protected 35 files.
- Zero auxiliary perception / BEV dense map heads.
- Planner network, RK2 KinematicBicycle, and Planner-side losses are reused unchanged.
- Counterfactual trajectories and asymmetric attention mask are training-only.
- Inference runs on N=64 main candidates with standard ONNX-compatible ops.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from .kinematic_bicycle import KinematicBicycle
from .mmp_geometry import sample_bev
from .navsim_listwise_scorer import InteractionBlock
from .navsim_mmp_head import mlp
from .navsim_v4_planner_head import (
    V4PlannerHead,
    energy,
    geometric_targets,
    road_distance,
)
from .physical_potential_losses import global_mean, pair_loss


def build_asymmetric_mask(n_total: int, n_main: int, device: torch.device) -> torch.Tensor:
    """Boolean self-attention mask [N, N] where True means masked (disallowed).

    - Main queries [0:n_main] attend ONLY to main keys [0:n_main].
    - CF queries [n_main:n_total] attend to main keys [0:n_main] and themselves (row == col).
    """
    mask = torch.ones((n_total, n_total), dtype=torch.bool, device=device)
    mask[:n_main, :n_main] = False
    if n_total > n_main:
        mask[n_main:, :n_main] = False
        idx = torch.arange(n_main, n_total, device=device)
        mask[idx, idx] = False
    return mask


class MaskedInteractionBlock(InteractionBlock):
    """InteractionBlock with optional self_attn_mask (None at inference)."""

    def forward(self, q: torch.Tensor, global_tokens: torch.Tensor,
                self_attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        context = self.kv_norm(global_tokens)
        q = q + self.cross(self.cross_norm(q), context, context, need_weights=False)[0]
        normalized = self.self_norm(q)
        if self_attn_mask is None:
            attn_out = self.self_attn(normalized, normalized, normalized, need_weights=False)[0]
        else:
            attn_out = self.self_attn(
                normalized, normalized, normalized,
                attn_mask=self_attn_mask, need_weights=False,
            )[0]
        q = q + attn_out
        return q + self.ffn(self.ffn_norm(q))


class CounterfactualPerturber(nn.Module):
    """Training-only control-space counterfactual trajectory generator.

    Operates strictly in the normalized curvature control space u_knots in (-1, 1)
    of V4's KinematicBicycle (which enforces |kappa| <= min(0.185, 4.5/(v^2+1))
    and preserves longitudinal acceleration a_knots bit-for-bit).
    """

    def __init__(
        self,
        num_anchors: int = 16,
        num_top: int = 8,
        near_range: tuple[float, float] = (0.10, 0.30),
        wide_range: tuple[float, float] = (0.35, 0.70),
        near_prob: float = 0.5,
        late_onset_prob: float = 0.5,
        min_arc_length: float = 0.5,
        u_clamp: float = 0.98,
    ):
        super().__init__()
        assert 0 <= num_top <= num_anchors <= 64
        self.num_anchors = int(num_anchors)
        self.num_top = int(num_top)
        self.near_range = (float(near_range[0]), float(near_range[1]))
        self.wide_range = (float(wide_range[0]), float(wide_range[1]))
        self.near_prob = float(near_prob)
        self.late_onset_prob = float(late_onset_prob)
        self.min_arc_length = float(min_arc_length)
        self.u_clamp = float(u_clamp)
        # On V4's 8 control knots (0.5..4.0 s), W_interp maps:
        # - knots 0..1 -> t in [0.05, 0.95] s
        # - knot 1 -> knot 2 linear ramp over t in [1.05, 1.45] s (~0.4 s transition)
        # - knots 2..7 -> t in [1.55, 3.95] s
        self.register_buffer(
            'late_envelope',
            torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def forward(
        self,
        z_main: torch.Tensor,
        poses_main_8: torch.Tensor,
        vx: torch.Tensor,
        bike: KinematicBicycle,
        gt_target: torch.Tensor | None = None,
        im_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast('cuda', enabled=False):
            z_main = z_main.detach().float()
            poses_main_8 = poses_main_8.detach().float()
            vx = vx.detach().float()
            b, k_main = z_main.shape[:2]
            device = z_main.device

            # 1. Anchor selection: Top-8 (closest to GT or highest im_logits) + 8 random from remaining 56
            if gt_target is not None:
                gt_xy = gt_target.detach().float()[:, None, :, :2]
                ade = (poses_main_8[..., :2] - gt_xy).norm(dim=-1).mean(dim=-1)
                order = ade.argsort(dim=1, descending=False)
            elif im_logits is not None:
                order = im_logits.detach().float().argsort(dim=1, descending=True)
            else:
                disp_norm = poses_main_8[..., -1, :2].norm(dim=-1)
                order = disp_norm.argsort(dim=1, descending=True)

            n_rand = self.num_anchors - self.num_top
            anchor_idx_list = []
            for i in range(b):
                top_ids = order[i, :self.num_top]
                rest_ids = order[i, self.num_top:]
                perm = torch.randperm(rest_ids.numel(), device=device)[:n_rand]
                anchor_idx_list.append(torch.cat([top_ids, rest_ids[perm]], dim=0))
            anchor_idx = torch.stack(anchor_idx_list, dim=0)  # [B, M]

            row = torch.arange(b, device=device)[:, None]
            z_anchor = z_main[row, anchor_idx]  # [B, M, 8, 2]

            # 2. Pair left (+1) and right (-1) perturbations -> K_cf = 2 * M = 32
            z_pair = z_anchor.repeat_interleave(2, dim=1)  # [B, 2M, 8, 2]
            k_cf = z_pair.shape[1]
            signs = torch.tensor([1.0, -1.0], device=device, dtype=torch.float32).repeat(self.num_anchors)
            signs = signs[None, :, None]  # [1, 2M, 1]

            bound = 1.0 - torch.finfo(torch.float32).eps
            u_pair = z_pair[..., 1].tanh().clamp(-bound, bound)  # [B, 2M, 8]

            # Two-tier magnitude in normalized curvature space u in (-1, 1)
            is_near = torch.rand((b, k_cf, 1), device=device) < self.near_prob
            du_near = torch.empty((b, k_cf, 1), device=device).uniform_(*self.near_range)
            du_wide = torch.empty((b, k_cf, 1), device=device).uniform_(*self.wide_range)
            du = torch.where(is_near, du_near, du_wide)

            # Time onset envelope: 50% from t=0s, 50% smooth linear ramp starting at t=1.0s (~0.4s)
            is_late = torch.rand((b, k_cf, 1), device=device) < self.late_onset_prob
            env = torch.where(is_late, self.late_envelope.to(device)[None, None, :], torch.ones_like(u_pair))

            u_cf = (u_pair + signs * du * env).clamp(-self.u_clamp, self.u_clamp)
            z_cf = torch.stack([z_pair[..., 0], torch.atanh(u_cf)], dim=-1)

            # 3. Exact V4 RK2 bicycle integration in FP32
            cf_bike = bike(z_cf, vx)
            poses_cf_20 = cf_bike['traj_20']  # [B, 32, 20, 3]

            # 4. Low-speed degeneration filter: cumulative arc length >= 0.5 m
            diffs = torch.diff(
                poses_cf_20[..., :2], dim=2,
                prepend=torch.zeros_like(poses_cf_20[:, :, :1, :2]),
            )
            arc_len = diffs.norm(dim=-1).sum(dim=-1)  # [B, 32]
            cf_valid_traj = arc_len >= self.min_arc_length

            return dict(
                poses_cf_20=poses_cf_20,
                cf_valid_traj=cf_valid_traj,
                cf_arc_len=arc_len,
                anchor_idx=anchor_idx,
                z_cf=z_cf,
                cf_bike=cf_bike,
            )


class StepMarginPhysicalScorer(nn.Module):
    """V4-B PhysicalScorer with time-preserving 10-step BEV sampling,
    asymmetric CF isolation, and per-step road physical margin regression.
    """

    def __init__(self, n_main: int = 64, gamma: float = 6.0, m_offset: float = 0.20):
        super().__init__()
        self.n_main = int(n_main)
        self.gamma = float(gamma)
        self.m_offset = float(m_offset)

        # 10 queried steps (indices 1, 3, ..., 19 from 20-step trajectory)
        self.trajectory = mlp(10 * 4, 512, 256)
        self.local_reduce = nn.Linear(256, 32)
        # Path A: per-step feature preserving temporal alignment -> [B, N, 10, 128]
        self.step_mlp = nn.Sequential(nn.Linear(9 * 32, 128), nn.LayerNorm(128), nn.ReLU())
        # Path B: trajectory-level local feature for InteractionBlock & C/H -> [B, N, 256]
        self.local_embed = nn.Sequential(nn.Linear(10 * 9 * 32, 256), nn.LayerNorm(256), nn.ReLU())

        self.global_embed = nn.Linear(256, 256)
        self.global_position = nn.Linear(2, 256)
        self.ego_embed = mlp(4, 128, 256)
        self.blocks = nn.ModuleList([MaskedInteractionBlock(), MaskedInteractionBlock()])
        self.out_ln = nn.LayerNorm(256)

        # Collision & Headway heads (identical architecture to V4, main 64 only)
        self.col_head = mlp(512, 256, 1)
        self.hw_head = mlp(512, 256, 1)

        # Imitation head (identical architecture to V4, main 64 only)
        self.command_embed = mlp(5, 128, 256)
        self.command_gate = nn.Linear(256, 256)
        self.im = mlp(256, 256, 1)

        # Per-step Road physical margin head (runs on all N trajectories)
        self.road_q_proj = nn.Linear(256, 128)
        self.step_pe = mlp(6, 128, 256)
        self.road_margin_head = mlp(256, 128, 1)

        x, y = torch.meshgrid(torch.tensor([-0.5, 1.5, 3.5]), torch.arange(-1.0, 2.0), indexing='ij')
        self.register_buffer('offsets', torch.stack((x, y), -1).reshape(9, 2))
        y_g, x_g = torch.meshgrid(torch.arange(16), torch.arange(16), indexing='ij')
        self.register_buffer('coords', torch.stack((x_g, y_g), -1).reshape(256, 2).float() / 8 - 15 / 16)
        self.register_buffer('step_idx_norm', torch.arange(10, dtype=torch.float32) / 9.0)

    def forward(
        self,
        bev: torch.Tensor,
        poses_20: torch.Tensor,
        ego: torch.Tensor,
        command: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Run the lightweight scorer in IEEE FP32 even under BF16/TF32 autocast so that:
        # 1) grid_sample, trajectory geometry, and margin regression have full FP32 precision;
        # 2) N=64 vs N=96 asymmetric mask isolation holds to <1e-5 in both FP32 and BF16+TF32 training.
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if not torch.onnx.is_in_onnx_export():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.amp.autocast('cuda', enabled=False):
                return self._forward_fp32(bev, poses_20, ego, command)
        finally:
            if not torch.onnx.is_in_onnx_export():
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _forward_fp32(
        self,
        bev: torch.Tensor,
        poses_20: torch.Tensor,
        ego: torch.Tensor,
        command: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if True:
            bev_f = bev.float()
            ego_f = ego.float()
            cmd_f = command.float()
            poses_20_f = poses_20.detach().float()
            poses_10 = poses_20_f[:, :, 1::2]  # [B, N, 10, 3], indices 1,3,...,19
            yaw = poses_10[..., 2:3]
            cs, sn = yaw.cos(), yaw.sin()
            ox, oy = self.offsets.unbind(-1)
            grid = poses_10[..., None, :2] + torch.stack((ox * cs - oy * sn, ox * sn + oy * cs), -1)
            sampled = sample_bev(bev_f, grid)  # [B, N, 10, 9, 256]
            # Instantaneous speed at the 10 queried steps (0.2 s interval), normalized by 20 m/s
            v_10 = (poses_20_f[:, :, 1::2, :2] - poses_20_f[:, :, 0::2, :2]).norm(dim=-1, keepdim=True) / 4.0
            traj_in = torch.cat((poses_10[..., :2] / 50.0, sn, cs), -1).flatten(2)  # [B, N, 40]
            b, n = poses_10.shape[:2]
            k_norm = self.step_idx_norm[None, None, :, None].expand(b, n, 10, 1)
            pe_in = torch.cat((k_norm, poses_10[..., 0:1] / 50.0, poses_10[..., 1:2] / 20.0, cs, sn, v_10), dim=-1)

            # Dual-path local BEV features
            step_feat = self.local_reduce(sampled).flatten(3)  # [B, N, 10, 288]
            h_step = self.step_mlp(step_feat)                  # [B, N, 10, 128]
            local_traj = self.local_embed(step_feat.flatten(2))  # [B, N, 256]

            query = self.trajectory(traj_in)
            q = query + local_traj + self.ego_embed(ego_f)[:, None]

            # Standard ONNX AveragePool (128x128 -> 16x16)
            glob = F.avg_pool2d(bev_f, kernel_size=8, stride=8).flatten(2).transpose(1, 2)
            context = self.global_embed(glob) + self.global_position(self.coords)[None]

            # Asymmetric self-attention mask: strictly training-only when N > n_main
            self_attn_mask = None
            if self.training and n > self.n_main:
                self_attn_mask = build_asymmetric_mask(n, self.n_main, q.device)

            for block in self.blocks:
                q = block(q, context, self_attn_mask=self_attn_mask)
            q = self.out_ln(q)

            # Slice main candidates for C, H, and Imitation
            if self.training and n > self.n_main:
                q_main = q[:, :self.n_main]
                local_main = local_traj[:, :self.n_main]
            else:
                q_main = q
                local_main = local_traj

            features_main = torch.cat((q_main, local_main), dim=-1)
            z_col = self.col_head(features_main)
            z_hw = self.hw_head(features_main)

            null = torch.zeros_like(cmd_f[:, :1])
            if self.training:
                null = (torch.rand_like(null) < 0.4).to(cmd_f)
            cond = self.command_embed(torch.cat((cmd_f * (1.0 - null), null), -1))[:, None]
            z_im = self.im(q_main + self.command_gate(cond).sigmoid() * cond).squeeze(-1)

            # Per-step Road physical margin head (all N trajectories)
            q_road = self.road_q_proj(q).unsqueeze(2).expand(-1, -1, 10, -1)
            road_feat = torch.cat((q_road, h_step), dim=-1) + self.step_pe(pe_in)
            road_m_hat = self.road_margin_head(road_feat).squeeze(-1)  # [B, N, 10]
            road_M_hat = road_m_hat.min(dim=-1).values                 # [B, N]

            # Physical cliff logit for main 64: sigmoid(z_road_cliff) == sigmoid(gamma * (M_hat - m_offset))
            M_hat_main = road_M_hat[:, :self.n_main] if (self.training and n > self.n_main) else road_M_hat
            z_road_cliff = (self.gamma * (M_hat_main - self.m_offset)).unsqueeze(-1)
            z_safe = torch.cat((z_road_cliff, z_col, z_hw), dim=-1)  # [B, 64, 3]

            return dict(
                z_safe=z_safe,
                z_im=z_im,
                road_m_hat=road_m_hat,
                road_M_hat=road_M_hat,
                q_out=q,
            )


class V4BPlannerHead(V4PlannerHead):
    """V4PlannerHead extended with StepMarginPhysicalScorer and training-only CounterfactualPerturber.

    Preserves V4's Planner layers, RK2 KinematicBicycle, and generate() 100% unchanged.
    """

    def __init__(
        self,
        generator,
        controls,
        energy_cfg: dict,
        use_truncated_diffusion: bool = False,
        road_head_type: str = 'step_margin',
        use_cf_road: bool = True,
        road_cliff: dict | None = None,
        cf_cfg: dict | None = None,
    ):
        super().__init__(generator, controls, energy_cfg, use_truncated_diffusion=use_truncated_diffusion)
        self.road_head_type = str(road_head_type)
        self.use_cf_road = bool(use_cf_road)
        cliff = road_cliff or {}
        self.gamma = float(cliff.get('gamma', 6.0))
        self.m_offset = float(cliff.get('m_offset', 0.20))

        if self.road_head_type == 'step_margin':
            self.scorer = StepMarginPhysicalScorer(n_main=64, gamma=self.gamma, m_offset=self.m_offset)
        elif self.road_head_type != 'binary':
            raise ValueError(f'Unknown road_head_type: {self.road_head_type}')

        self.cf_perturber = CounterfactualPerturber(**(cf_cfg or {})) if self.use_cf_road else None

    def generate(self, bev, ego, permutation):
        # Run Planner ControlLayers and RK2 KinematicBicycle in FP32 for exact
        # compatibility with V4's ControlLayer (sample_bev + base_offsets) and RK2.
        with torch.amp.autocast('cuda', enabled=False):
            return super().generate(bev.float(), ego.float(), permutation)

    def forward(self, bev, ego_status, command, permutation=None, gt_target=None):
        init, layers = self.generate(bev, ego_status, permutation)
        last = layers[-1]
        poses_8 = last['traj_8']
        poses_20 = last['traj_20']

        if self.road_head_type == 'binary':
            safe, im = self.scorer(bev, poses_8.detach(), ego_status, command)
            choice = energy(last, safe, im, **self.energy_cfg)
            selected = poses_8[torch.arange(len(bev), device=bev.device), choice['selected']]
            return dict(layers=layers, traj_8_init=init, poses=selected, z_safe=safe, z_im=im, **choice)

        # V4-B step_margin path
        cf_info = None
        if self.training and self.use_cf_road and self.cf_perturber is not None:
            cf_info = self.cf_perturber(
                last['z'].detach(), poses_8.detach(), ego_status[:, 0], self.bike, gt_target=gt_target
            )
            poses_all_20 = torch.cat([poses_20.detach().float(), cf_info['poses_cf_20']], dim=1)
        else:
            poses_all_20 = poses_20.detach().float()

        sc = self.scorer(bev, poses_all_20, ego_status, command)
        choice = energy(last, sc['z_safe'], sc['z_im'], **self.energy_cfg)
        selected = poses_8[torch.arange(len(bev), device=bev.device), choice['selected']]

        out = dict(
            layers=layers,
            traj_8_init=init,
            poses=selected,
            z_safe=sc['z_safe'],
            z_im=sc['z_im'],
            road_m_hat=sc['road_m_hat'],
            road_M_hat=sc['road_M_hat'],
            poses_all_20=poses_all_20,
            **choice,
        )
        if cf_info is not None:
            out['cf_valid_traj'] = cf_info['cf_valid_traj']
            out['cf_arc_len'] = cf_info['cf_arc_len']
        return out


class NavsimPlannerV4B(NavsimPlannerV2A):
    """NavsimPlannerV2A subclass that keeps NativeLSS/backward projection FP32-safe
    under BF16 autocast and forwards optional training-only gt_target to V4BPlannerHead.
    """

    def encode_sweep(self, images, intrinsic, extrinsic, return_depth=False):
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
        # NativeLSS index_add and BackwardProjection grid_sample run in FP32 for BF16 safety
        with torch.amp.autocast('cuda', enabled=False):
            bev = (
                self.forward_projection(context.float(), depth.float(), intrinsic.float(), extrinsic.float())
                + self.backward_projection(context.float(), depth.float(), params)
            )
        return (bev, depth) if return_depth else bev

    def forward(self, features, return_details=False, probe=False):
        bev, depth = self.encode_bev(features, return_depth=True)
        gt_target = features.get('gt_target') if self.training else None
        output = self.planner_head(bev, features['ego_status'], features['command'], gt_target=gt_target)
        if return_details:
            output['bev'] = bev
            output['depth'] = depth
            return output
        return output['poses']


def _binary_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Fast pure-PyTorch AUROC for logging (returns 0.5 if single-class)."""
    s = scores.detach().float().reshape(-1)
    y = labels.detach().bool().reshape(-1)
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(s, descending=False)
    ranks = torch.arange(1, s.numel() + 1, device=s.device, dtype=torch.float64)
    # Handle ties via average rank? For continuous predictions, simple rank sum is accurate enough for TB logs.
    pos_ranks = ranks[y[order]].sum().item()
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def scorer_loss_v4b(
    pred: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    ego: torch.Tensor,
    road_cfg: dict | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
    """Compute V4-B scorer loss (FP32) and detailed diagnostics.

    Returns:
        total_scorer_loss: L_road_scorer + L_ch_imit
        components: dict with 'road_scorer', 'ch_imit', 'road_step', 'road_min', 'road_rank'
        metrics: dict of float scalars for TensorBoard logging
    """
    cfg = road_cfg or {}
    w_step = float(cfg.get('w_step', 1.0))
    w_min = float(cfg.get('w_min', 0.5))
    w_rank = float(cfg.get('w_rank', 0.3))
    lambda_cf = float(cfg.get('lambda_cf', 0.5))
    road_loss_scale = float(cfg.get('road_loss_scale', 1.0))
    clamp_band = float(cfg.get('clamp_band', 2.0))
    n_main = 64

    with torch.amp.autocast('cuda', enabled=False):
        last = pred['layers'][-1]
        poses_all_20 = pred['poses_all_20'].detach().float()  # [B, N, 20, 3]
        b, n = poses_all_20.shape[:2]
        device = poses_all_20.device

        m_hat = pred['road_m_hat'].float()  # [B, N, 10]
        M_hat = pred['road_M_hat'].float()  # [B, N]

        # 1. 20-step 4-circle SDF query & 2:1 binning into 10 steps (0.4 s bins)
        d_sub, valid_sub = road_distance(poses_all_20, labels)  # [B, N, 20, 4]
        d_bin = d_sub.reshape(b, n, 10, 8)
        valid_bin = valid_sub.reshape(b, n, 10, 8)

        valid_step = valid_bin.any(dim=-1)  # [B, N, 10]
        if n > n_main and 'cf_valid_traj' in pred:
            cf_ok = pred['cf_valid_traj'].bool()  # [B, N - 64]
            valid_step = torch.cat([valid_step[:, :n_main], valid_step[:, n_main:] & cf_ok[:, :, None]], dim=1)

        m_gt_raw = d_bin.masked_fill(~valid_bin, torch.inf).amin(dim=-1)
        m_gt = torch.where(valid_step, m_gt_raw, torch.zeros_like(m_gt_raw))
        y = m_gt.clamp(min=-clamp_band, max=clamp_band)

        # Sample type weights: 1.0 for main 64, lambda_cf for CF 32
        w_type = torch.ones((1, n, 1), device=device, dtype=torch.float32)
        if n > n_main:
            w_type[:, n_main:, :] = lambda_cf

        # 2. L_step: asymmetric boundary-focused Smooth L1 (beta=0.2)
        w_bnd = 1.0 + 2.0 * torch.exp(-(y.square()) / (2.0 * (0.75 ** 2)))
        w_asym = torch.where((y < 0.5) & (m_hat.detach() > y), 2.0, 1.0)
        w_step_total = w_bnd * w_asym * w_type * valid_step.float()
        step_err = F.smooth_l1_loss(m_hat, y, beta=0.2, reduction='none')
        L_step = global_mean((step_err * w_step_total).sum(), w_step_total.sum(), 1e-6)

        # 3. L_min: whole-trajectory bottleneck Smooth L1 (beta=0.2)
        valid_traj = valid_step.any(dim=-1)  # [B, N]
        M_gt_raw = y.masked_fill(~valid_step, torch.inf).amin(dim=-1)
        M_gt = torch.where(valid_traj, M_gt_raw, torch.zeros_like(M_gt_raw))
        w_asym_min = torch.where((M_gt < 0.5) & (M_hat.detach() > M_gt), 2.0, 1.0)
        w_min_total = w_asym_min * w_type.squeeze(-1) * valid_traj.float()
        min_err = F.smooth_l1_loss(M_hat, M_gt, beta=0.2, reduction='none')
        L_min = global_mean((min_err * w_min_total).sum(), w_min_total.sum(), 1e-6)

        # 4. L_rank: intra-frame safe/violation pairwise ranking (main 64 only)
        M_gt_main = M_gt[:, :n_main]
        M_hat_main = M_hat[:, :n_main]
        v_main = valid_traj[:, :n_main]
        safe_mask = (M_gt_main >= 0.2) & v_main
        viol_mask = (M_gt_main < 0.0) & v_main
        pair_mask = safe_mask.unsqueeze(2) & viol_mask.unsqueeze(1)  # [B, 64, 64]
        count = pair_mask.sum(dim=(1, 2))
        diff = M_hat_main.unsqueeze(2) - M_hat_main.unsqueeze(1)
        pair_val = F.softplus(5.0 * (0.3 - diff)) * pair_mask.float()
        L_rank = global_mean((pair_val.sum(dim=(1, 2)) / count.clamp_min(1)).sum(), (count > 0).sum())

        L_road_scorer = road_loss_scale * (w_step * L_step + w_min * L_min + w_rank * L_rank)

        # 5. C, H, and Imitation losses (main 64 only, identical to V4)
        y_geo = geometric_targets(last, labels, ego)  # [B, 64, 3]: (yr, yc, yh)
        z_ch = pred['z_safe'][..., 1:3].float()
        y_ch = y_geo[..., 1:3].float()
        im = pred['z_im'].float()

        bce_ch = F.binary_cross_entropy_with_logits(z_ch, y_ch, reduction='none').sum(-1).mean()
        pair_ch = (pair_loss(z_ch[..., 0], y_ch[..., 0]) + pair_loss(z_ch[..., 1], y_ch[..., 1])) / 3.0
        ade = (last['traj_8'].detach().float()[..., :2] - labels['target'].float()[:, None, :, :2]).norm(dim=-1).mean(-1)
        imit = -((-ade.square() / (2.0 * 0.5 ** 2)).softmax(-1) * im.log_softmax(-1)).sum(-1).mean()
        suppress = (-torch.log(1.0 - im.softmax(-1) + 1e-6) * (y_geo[..., :2] == 0).any(-1)).mean()
        L_ch_imit = bce_ch + 0.5 * pair_ch + imit + 0.25 * suppress

        total_scorer = L_road_scorer + L_ch_imit

        # Diagnostics (no grad)
        with torch.no_grad():
            abs_step = (m_hat - y).abs()
            mae_all = float((abs_step[valid_step].mean()).item()) if valid_step.any() else 0.0
            bnd_mask = valid_step & (y.abs() <= 1.0)
            mae_bnd = float((abs_step[bnd_mask].mean()).item()) if bnd_mask.any() else 0.0
            abs_min = (M_hat - M_gt).abs()
            mae_min = float((abs_min[valid_traj].mean()).item()) if valid_traj.any() else 0.0

            main_viol = float(((M_gt_main < 0.0) & v_main).sum().item() / max(int(v_main.sum().item()), 1))
            if n > n_main:
                v_cf = valid_traj[:, n_main:]
                cf_viol = float(((M_gt[:, n_main:] < 0.0) & v_cf).sum().item() / max(int(v_cf.sum().item()), 1))
            else:
                cf_viol = 0.0
            auroc = _binary_auroc(M_hat_main[v_main], y_geo[:, :n_main, 0][v_main] > 0.5) if v_main.any() else 0.5

        components = dict(
            road_scorer=L_road_scorer,
            ch_imit=L_ch_imit,
            road_step=L_step,
            road_min=L_min,
            road_rank=L_rank,
        )
        metrics = dict(
            loss_road_step=float(L_step.detach().item()),
            loss_road_min=float(L_min.detach().item()),
            loss_road_rank=float(L_rank.detach().item()),
            loss_ch_imit=float(L_ch_imit.detach().item()),
            road_step_mae_all=mae_all,
            road_step_mae_boundary=mae_bnd,
            road_min_mae=mae_min,
            main_viol_rate=main_viol,
            cf_viol_rate=cf_viol,
            road_geom_auroc=auroc,
        )
        return total_scorer, components, metrics
