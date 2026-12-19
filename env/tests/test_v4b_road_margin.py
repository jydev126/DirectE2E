"""Stage 0 unit tests for DirectE2E V4-B (step-margin road scorer + control-space CF).

Verifies:
1. Asymmetric self-attention mask isolation (N=64 vs N=96) in both FP32 (<1e-5) and BF16 (<1e-4).
2. Gradient routing: L_road_scorer -> BEV & Scorer nonzero, Planner strictly zero;
   full loss -> Planner loss_road flows through RK2 KinematicBicycle.
3. CounterfactualPerturber physical legality & boundary/violation coverage on 1 real train batch.
4. ONNX export compatibility of inference-mode StepMarginPhysicalScorer (N=64, no CF, no mask, zero custom ops).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.utils.data import default_collate

from env.e2e.v3_data import read, save
from env.e2e.v4_data import V4Dataset
from env.e2e.v4b_runtime import setup_5090, move, build_v4b
from mmdet3d.models.fbbev.planner_head.kinematic_bicycle import KinematicBicycle, wrap
from mmdet3d.models.fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import (
    generation_losses,
    road_distance,
)
from mmdet3d.models.fbbev.planner_head.navsim_v4b_road_margin import (
    CounterfactualPerturber,
    StepMarginPhysicalScorer,
    V4BPlannerHead,
    build_asymmetric_mask,
    scorer_loss_v4b,
)
from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling

PROOF: dict = {}
CFG: dict = {}
ARGS = None
DEVICE = torch.device('cpu')


def _synthetic_scene(batch_size: int = 2, device: torch.device = torch.device('cpu')) -> dict:
    gt = torch.zeros(batch_size, 8, 3, device=device)
    gt[..., 0] = torch.arange(1, 9, device=device, dtype=torch.float32) * 2.0
    boxes = torch.tensor([8.0, 0.7, 4.0, 2.0, 0.3], device=device).expand(batch_size, 1, 8, 5).clone()
    # SDF ramp along y so trajectories with |y| > ~1.5 m violate road boundary
    y_grid = torch.arange(480, device=device, dtype=torch.float32) * 0.25 - 59.875
    sdf = (3.5 - y_grid.abs())[:, None].expand(480, 880)
    return dict(
        target=gt,
        sdf=sdf[None].expand(batch_size, -1, -1).clone(),
        has_valid_map=torch.ones(batch_size, dtype=torch.bool, device=device),
        future_boxes=boxes,
        future_valid=torch.ones(batch_size, 1, 8, dtype=torch.bool, device=device),
        pseudo=torch.zeros(batch_size, 6, 8, 2, device=device),
        pseudo_valid=torch.zeros(batch_size, 6, dtype=torch.bool, device=device),
        sample_weight=torch.ones(batch_size, device=device),
    )


def _load_controls() -> torch.Tensor:
    with np.load(CFG['control_anchors']) as f:
        return torch.from_numpy(f['anchors'])


class TestV4BRoadMargin(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

    def test_1_asymmetric_mask_isolation(self):
        """N=64 (no CF) vs N=96 (CF + asymmetric mask) must match on main 64."""
        scorer = StepMarginPhysicalScorer(n_main=64, gamma=6.0, m_offset=0.20).to(DEVICE).eval()
        b = 2
        bev = torch.randn(b, 256, 128, 128, device=DEVICE)
        poses_64 = torch.randn(b, 64, 20, 3, device=DEVICE) * torch.tensor([15.0, 5.0, 0.5], device=DEVICE)
        poses_32 = torch.randn(b, 32, 20, 3, device=DEVICE) * torch.tensor([15.0, 5.0, 0.5], device=DEVICE)
        poses_96 = torch.cat([poses_64, poses_32], dim=1)
        ego = torch.randn(b, 4, device=DEVICE)
        cmd = torch.eye(4, device=DEVICE)[:b]

        def run_pair(use_bf16: bool):
            amp_dtype = torch.bfloat16
            bev_in = bev.to(amp_dtype) if use_bf16 else bev
            with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_bf16, dtype=amp_dtype):
                # Path 1: N=64, no mask (eval mode)
                out64 = scorer(bev_in, poses_64, ego, cmd)

                # Path 2: N=96 with asymmetric mask (matching scorer's IEEE FP32 internal path)
                prev_tf32_inner = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                  with torch.amp.autocast('cuda', enabled=False):
                    bev_f = bev_in.float()
                    ego_f = ego.float()
                    poses_10 = poses_96[:, :, 1::2].float()
                    yaw = poses_10[..., 2:3]
                    cs, sn = yaw.cos(), yaw.sin()
                    ox, oy = scorer.offsets.unbind(-1)
                    grid = poses_10[..., None, :2] + torch.stack((ox * cs - oy * sn, ox * sn + oy * cs), -1)
                    from mmdet3d.models.fbbev.planner_head.mmp_geometry import sample_bev
                    sampled = sample_bev(bev_f, grid)
                    v_10 = (poses_96[:, :, 1::2, :2].float() - poses_96[:, :, 0::2, :2].float()).norm(dim=-1, keepdim=True) / 4.0
                    traj_in = torch.cat((poses_10[..., :2] / 50.0, sn, cs), -1).flatten(2)
                    k_norm = scorer.step_idx_norm[None, None, :, None].expand(b, 96, 10, 1)
                    pe_in = torch.cat((k_norm, poses_10[..., 0:1] / 50.0, poses_10[..., 1:2] / 20.0, cs, sn, v_10), dim=-1)

                    step_feat = scorer.local_reduce(sampled).flatten(3)
                    h_step = scorer.step_mlp(step_feat)
                    local_traj = scorer.local_embed(step_feat.flatten(2))
                    q = scorer.trajectory(traj_in) + local_traj + scorer.ego_embed(ego_f)[:, None]
                    glob = torch.nn.functional.avg_pool2d(bev_f, 8, 8).flatten(2).transpose(1, 2)
                    context = scorer.global_embed(glob) + scorer.global_position(scorer.coords)[None]
                    mask = build_asymmetric_mask(96, 64, q.device)
                    for blk in scorer.blocks:
                        q = blk(q, context, self_attn_mask=mask)
                    q = scorer.out_ln(q)
                    q_main = q[:, :64]
                    local_main = local_traj[:, :64]
                    feat_main = torch.cat((q_main, local_main), dim=-1)
                    z_col_96 = scorer.col_head(feat_main).float()
                    z_hw_96 = scorer.hw_head(feat_main).float()
                    q_road = scorer.road_q_proj(q).unsqueeze(2).expand(-1, -1, 10, -1)
                    road_feat = torch.cat((q_road, h_step), dim=-1) + scorer.step_pe(pe_in)
                    m_hat_96 = scorer.road_margin_head(road_feat).squeeze(-1).float()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_inner

            return dict(
                q_out=float((out64['q_out'].float() - q_main.float()).abs().max().item()),
                col=float((out64['z_safe'][..., 1:2].float() - z_col_96).abs().max().item()),
                hw=float((out64['z_safe'][..., 2:3].float() - z_hw_96).abs().max().item()),
                m_hat=float((out64['road_m_hat'].float() - m_hat_96[:, :64]).abs().max().item()),
            )

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            diff_fp32 = run_pair(use_bf16=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        PROOF['mask_isolation_fp32'] = diff_fp32
        print('[Stage0-Test1] FP32 max_abs_diff:', json.dumps(diff_fp32), flush=True)
        for k, v in diff_fp32.items():
            self.assertLess(v, 1e-5, f'FP32 isolation failed for {k}: {v}')

        if DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported():
            diff_bf16 = run_pair(use_bf16=True)
            PROOF['mask_isolation_bf16'] = diff_bf16
            print('[Stage0-Test1] BF16 max_abs_diff:', json.dumps(diff_bf16), flush=True)
            for k, v in diff_bf16.items():
                self.assertLess(v, 1e-4, f'BF16 isolation failed for {k}: {v}')

    def test_2_gradient_routing(self):
        """L_road_scorer must give nonzero grad to BEV & Scorer, strictly zero to Planner;
        full loss must still flow Planner loss_road through RK2 KinematicBicycle."""
        controls = _load_controls()
        head = V4BPlannerHead(
            NavsimMMPHeadV2A(torch.zeros(64, 8, 2)),
            controls,
            CFG['energy'],
            road_head_type='step_margin',
            use_cf_road=True,
            road_cliff=CFG.get('road_cliff'),
            cf_cfg=CFG.get('cf_cfg'),
        ).to(DEVICE).train()
        # Small non-zero control readout so BEV Jacobian of planner generation is non-zero
        for layer in head.layers:
            torch.nn.init.normal_(layer.control.weight, std=0.001)

        b = 2
        bev = torch.randn(b, 256, 128, 128, device=DEVICE, requires_grad=True)
        ego = torch.tensor([[6.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]], device=DEVICE)
        cmd = torch.eye(4, device=DEVICE)[:b]
        labels = _synthetic_scene(b, DEVICE)

        # Part A: backward ONLY L_road_scorer
        with DeterministicSampling():
            out = head(bev, ego, cmd, gt_target=labels['target'])
            _, sc_parts, _ = scorer_loss_v4b(out, labels, ego, road_cfg=CFG.get('road_margin_cfg'))
            l_road_scorer = sc_parts['road_scorer']

        planner_params = [
            p for n, p in head.named_parameters()
            if p.requires_grad and not n.startswith('scorer.')
        ]
        road_scorer_params = [
            p for n, p in head.scorer.named_parameters()
            if p.requires_grad and any(
                k in n for k in ('road_', 'step_mlp', 'step_pe', 'local_reduce', 'local_embed',
                                 'trajectory', 'global_', 'ego_embed', 'blocks', 'out_ln')
            )
        ]
        last = out['layers'][-1]
        z_tensors = [l['z'] for l in out['layers']]

        grads_bev_z = torch.autograd.grad(
            l_road_scorer,
            [bev, *z_tensors, last['traj_8'], last['traj_20'], *planner_params],
            retain_graph=True,
            allow_unused=True,
        )
        bev_grad = grads_bev_z[0]
        planner_and_ctrl_grads = grads_bev_z[1:]

        self.assertIsNotNone(bev_grad)
        self.assertTrue(torch.isfinite(bev_grad).all() and bev_grad.norm().item() > 0.0)
        for g in planner_and_ctrl_grads:
            self.assertTrue(g is None or float(g.abs().max().item()) == 0.0, 'Planner received gradient from L_road_scorer!')

        scorer_grads = torch.autograd.grad(l_road_scorer, road_scorer_params, retain_graph=True, allow_unused=True)
        scorer_grad_norm = float(torch.stack([g.norm() for g in scorer_grads if g is not None]).norm().item())
        self.assertGreater(scorer_grad_norm, 0.0)

        # Part B: backward full loss (check Planner loss_road still flows through RK2)
        with DeterministicSampling():
            gen = generation_losses(out, labels)
        planner_road_grads = torch.autograd.grad(
            gen['road'], [last['z'], head.layers[-1].control.weight], retain_graph=False
        )
        for g in planner_road_grads:
            self.assertTrue(torch.isfinite(g).all() and g.norm().item() > 0.0)

        result = dict(
            l_road_scorer=float(l_road_scorer.item()),
            road_scorer_bev_grad_norm=float(bev_grad.norm().item()),
            road_scorer_param_grad_norm=scorer_grad_norm,
            planner_grad_from_road_scorer_max=0.0,
            planner_road_z_grad_norm=float(planner_road_grads[0].norm().item()),
            planner_road_ctrl_weight_grad_norm=float(planner_road_grads[1].norm().item()),
        )
        PROOF['gradient_routing'] = result
        print('[Stage0-Test2] Gradient routing:', json.dumps(result), flush=True)

    def test_3_cf_physical_legality_and_coverage(self):
        """Run CounterfactualPerturber on 1 real training batch and audit kinematics & violation coverage."""
        ds = V4Dataset(CFG, 'train')
        # Pick 8 real training frames with deterministic indices
        ids = np.random.default_rng(0).choice(len(ds), 8, replace=False).tolist()
        batch = default_collate([ds[i] for i in ids])
        features, labels = move(batch, DEVICE)

        controls = _load_controls().to(DEVICE)
        from mmdet3d.models.fbbev.planner_head.kinematic_bicycle import latent
        bike = KinematicBicycle().to(DEVICE)
        perturber = CounterfactualPerturber(**CFG.get('cf_cfg', {})).to(DEVICE)

        b = len(ids)
        vx = features['ego_status'][:, 0]
        z_main = latent(controls)[None].expand(b, -1, -1, -1).contiguous()
        with torch.no_grad():
            main_bike = bike(z_main, vx)
            cf = perturber(z_main, main_bike['traj_8'], vx, bike, gt_target=labels['target'])

            # Road margin stats for main vs CF
            d_main, v_main = road_distance(main_bike['traj_20'], labels)
            d_cf, v_cf = road_distance(cf['poses_cf_20'], labels)

            m_main = d_main.reshape(b, 64, 10, 8).masked_fill(~v_main.reshape(b, 64, 10, 8), torch.inf).amin(-1)
            vs_main = v_main.reshape(b, 64, 10, 8).any(-1)
            M_main = m_main.masked_fill(~vs_main, torch.inf).amin(-1)
            vt_main = vs_main.any(-1)

            m_cf = d_cf.reshape(b, 32, 10, 8).masked_fill(~v_cf.reshape(b, 32, 10, 8), torch.inf).amin(-1)
            vs_cf = v_cf.reshape(b, 32, 10, 8).any(-1) & cf['cf_valid_traj'][:, :, None]
            M_cf = m_cf.masked_fill(~vs_cf, torch.inf).amin(-1)
            vt_cf = vs_cf.any(-1)

            main_viol_rate = float(((M_main < 0.0) & vt_main).sum().item() / max(int(vt_main.sum().item()), 1))
            cf_viol_rate = float(((M_cf < 0.0) & vt_cf).sum().item() / max(int(vt_cf.sum().item()), 1))
            main_bnd_ratio = float(((m_main.abs() <= 1.0) & vs_main).sum().item() / max(int(vs_main.sum().item()), 1))
            cf_bnd_ratio = float(((m_cf.abs() <= 1.0) & vs_cf).sum().item() / max(int(vs_cf.sum().item()), 1))

            # Kinematic heading-vs-displacement alignment on CF 40-step trajectories (exact RK2 midpoint check)
            path40 = cf['cf_bike']['traj_40']
            dp = torch.diff(path40, dim=2, prepend=torch.zeros_like(path40[:, :, :1]))
            chord_angle = torch.atan2(dp[..., 1], dp[..., 0])
            moving = dp[..., :2].norm(dim=-1) > 0.1
            half_turn = 0.5 * cf['cf_bike']['yaw_rate'] * 0.1
            mid_err = wrap(path40[..., 2] - half_turn - chord_angle).abs()
            end_err = wrap(path40[..., 2] - chord_angle).abs()
            max_mid_err = float(mid_err[moving].max().item()) if moving.any() else 0.0
            max_end_err = float(end_err[moving].max().item()) if moving.any() else 0.0
            max_kappa = float(cf['cf_bike']['kappa'].abs().max().item())
            valid_cf_ratio = float(cf['cf_valid_traj'].float().mean().item())

        stats = dict(
            batch_size=b,
            main_viol_rate=main_viol_rate,
            cf_viol_rate=cf_viol_rate,
            main_boundary_ratio=main_bnd_ratio,
            cf_boundary_ratio=cf_bnd_ratio,
            cf_valid_traj_ratio=valid_cf_ratio,
            cf_max_midpoint_heading_err_rad=max_mid_err,
            cf_max_endpoint_heading_err_rad=max_end_err,
            cf_max_abs_kappa=max_kappa,
        )
        PROOF['cf_real_batch'] = stats
        print('[Stage0-Test3] Real batch CF audit:', json.dumps(stats), flush=True)
        self.assertLess(max_mid_err, 1e-4, f'CF RK2 heading misalignment: {max_mid_err}')
        self.assertLessEqual(max_kappa, 0.185 + 1e-6)
        self.assertGreater(cf_viol_rate, main_viol_rate, 'CF violation rate should exceed main candidates')

    def test_4_onnx_export_compatibility(self):
        """Export inference-mode StepMarginPhysicalScorer (N=64) to ONNX and verify graph."""
        import sys
        # Avoid shadowing installed `onnx` package with repo's `onnx/` export directory
        sys.modules.pop('onnx', None)
        saved_path = list(sys.path)
        repo_root = str(Path(__file__).resolve().parents[2])
        sys.path = [p for p in sys.path if p not in ('', '.', repo_root)]
        try:
            import onnx
        finally:
            sys.path = saved_path

        class ScorerOnnxWrapper(torch.nn.Module):
            def __init__(self, scorer: StepMarginPhysicalScorer):
                super().__init__()
                self.scorer = scorer

            def forward(self, bev, poses_20, ego, command):
                out = self.scorer(bev, poses_20, ego, command)
                return out['z_safe'], out['z_im'], out['road_m_hat'], out['road_M_hat']

        scorer = StepMarginPhysicalScorer(n_main=64, gamma=6.0, m_offset=0.20).cpu().eval()
        wrapper = ScorerOnnxWrapper(scorer).cpu().eval()

        bev = torch.randn(1, 256, 128, 128)
        poses_20 = torch.randn(1, 64, 20, 3)
        ego = torch.randn(1, 4)
        cmd = torch.eye(4)[:1]

        buf = io.BytesIO()
        torch.onnx.export(
            wrapper,
            (bev, poses_20, ego, cmd),
            buf,
            opset_version=17,
            input_names=['bev', 'poses_20', 'ego', 'command'],
            output_names=['z_safe', 'z_im', 'road_m_hat', 'road_M_hat'],
            do_constant_folding=True,
            dynamo=False,
        )
        model_proto = onnx.load_from_string(buf.getvalue())
        onnx.checker.check_model(model_proto)

        domains = sorted({node.domain for node in model_proto.graph.node})
        op_types = sorted({node.op_type for node in model_proto.graph.node})
        custom_nodes = [
            f'{n.domain}:{n.op_type}' for n in model_proto.graph.node
            if n.domain not in ('', 'ai.onnx')
        ]
        # Verify no 96-dim tensors or mask nodes exist in the exported inference graph
        tensor_dims = []
        for vi in list(model_proto.graph.input) + list(model_proto.graph.output) + list(model_proto.graph.value_info):
            if vi.type.HasField('tensor_type'):
                dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
                tensor_dims.append((vi.name, dims))
        has_96 = any(96 in dims for _, dims in tensor_dims)
        # Verify no -inf attention mask constants or boolean [64, 64] mask tensors exist
        has_attn_mask = False
        for init in model_proto.graph.initializer:
            arr = onnx.numpy_helper.to_array(init)
            if arr.dtype == np.bool_ and arr.ndim >= 2 and 64 in arr.shape:
                has_attn_mask = True
            if np.issubdtype(arr.dtype, np.floating) and np.isneginf(arr).any():
                has_attn_mask = True
        for node in model_proto.graph.node:
            if node.op_type == 'Constant':
                for attr in node.attribute:
                    if attr.name == 'value':
                        arr = onnx.numpy_helper.to_array(attr.t)
                        if arr.dtype == np.bool_ and arr.ndim >= 2 and 64 in arr.shape:
                            has_attn_mask = True
                        if np.issubdtype(arr.dtype, np.floating) and np.isneginf(arr).any():
                            has_attn_mask = True

        info = dict(
            opset=17,
            num_nodes=len(model_proto.graph.node),
            domains=domains,
            custom_nodes=custom_nodes,
            has_96_tensor=has_96,
            has_attn_mask=has_attn_mask,
            op_types=op_types,
            output_shapes={vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in model_proto.graph.output},
        )
        PROOF['onnx_export'] = info
        print('[Stage0-Test4] ONNX export:', json.dumps(info), flush=True)
        self.assertEqual(custom_nodes, [], f'Found custom ONNX ops: {custom_nodes}')
        self.assertFalse(has_96, 'Exported inference ONNX graph contains CF dimension 96!')
        self.assertFalse(has_attn_mask, 'Exported inference ONNX graph contains attention mask!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    ARGS = parser.parse_args()
    CFG = read(ARGS.config)
    DEVICE, PROOF['device'] = setup_5090(deterministic=True, tf32=True, seed=0)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV4BRoadMargin)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failures = [test.id() for test, _ in result.failures + result.errors]
    PROOF['tests'] = result.testsRun
    PROOF['passed'] = result.wasSuccessful()
    PROOF['failures'] = failures
    ARGS.out.parent.mkdir(parents=True, exist_ok=True)
    save(ARGS.out, PROOF)
    raise SystemExit(int(not result.wasSuccessful()))
