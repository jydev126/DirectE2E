"""TOAD (Test-Time Trajectory Optimization via CEM) plugged directly into our frozen DirectE2E NavsimPlannerV2A.

Zero external models, zero external weights, zero retraining:
- Uses ONLY our frozen `configs/e2e/navsim_base.json` (`epoch_8.pth` EMA) as both
  the proposal generator AND the test-time trajectory reward function (`score_fn`).
- Reuses BEV + global_tokens + ego + command features ONCE per scene.
- Scoring is done in the final decoder layer's *input* space: a candidate is the
  layer-1 output trajectory the native head would feed into layer 2.  The K/V of
  self-attention is the native layer's own post-fusion tensor for the frozen 64
  proposals (not the pre-layer q), and the emitted pose adds the layer's learned
  residual displacement.  Thus `score_fn(native layer-1 poses)` reproduces the
  native per-proposal scores and `score_fn(...)[1]` reproduces the native poses.
- `logsumexp(z_im_base)` over the native 64 proposals keeps imitation
  log-probabilities invariant to the CEM sample count.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
import lzma
import os
from pathlib import Path
import pickle
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from env.navsim.data import features as extract_navsim_features, sensor_config
from env.navsim.device_guard import initialize_guard
from env.navsim.evaluate import balanced_subset
from env.navsim.visual_config import validate_visual_checkpoint
from mmdet3d.models.fbbev.planner_head.mmp_geometry import headings, sample_bev
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A

# Official NAVSIM / TOAD comfort thresholds
MAX_ABS_MAG_JERK = 8.37
MAX_ABS_LAT_ACCEL = 4.89
MAX_LON_ACCEL = 2.40
MIN_LON_ACCEL = -4.05
MAX_ABS_YAW_ACCEL = 1.93
MAX_ABS_LON_JERK = 4.13
MAX_ABS_YAW_RATE = 0.95


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def bicycle_rollout(controls: torch.Tensor, init_speed: torch.Tensor, dt: float = 0.5):
    """Forward-Euler kinematic-bicycle rollout with mid-point evaluation."""
    b, n, p, _ = controls.shape
    a = controls[..., 0]
    omega = controls[..., 1]
    v0 = init_speed.view(b, 1).expand(b, n).contiguous()
    speeds_end = (v0[..., None] + torch.cumsum(a * dt, dim=-1)).clamp_min(0.0)
    speeds_start = torch.cat([v0[..., None], speeds_end[..., :-1]], dim=-1)
    v_mid = 0.5 * (speeds_start + speeds_end)

    headings_end = torch.cumsum(omega * dt, dim=-1)
    zero = torch.zeros(b, n, 1, device=controls.device, dtype=controls.dtype)
    headings_start = torch.cat([zero, headings_end[..., :-1]], dim=-1)
    theta_mid = 0.5 * (headings_start + headings_end)

    x = torch.cumsum(v_mid * torch.cos(theta_mid) * dt, dim=-1)
    y = torch.cumsum(v_mid * torch.sin(theta_mid) * dt, dim=-1)
    return torch.stack([x, y, headings_end], dim=-1), speeds_end


def proposals_to_controls(proposals: torch.Tensor, init_speed: torch.Tensor, dt: float = 0.5):
    """Exact inverse of ``bicycle_rollout``'s midpoint-speed integration.

    ``bicycle_rollout`` advances position with the segment-midpoint speed
    ``v_mid[i] = v_start[i] + a[i] * dt / 2``.  The old implementation inverted
    the first segment as ``(v_mid[0] - v0) / dt``, which halves the first
    acceleration, and used the previous *midpoint* speed as the next segment's
    start speed.  Here each acceleration is solved from the true segment start
    speed and the previous segment's end speed is carried forward, so a
    round-trip through ``bicycle_rollout`` reproduces the segment-mean speeds.
    """
    b, n, p, _ = proposals.shape
    zero = torch.zeros(b, n, 1, device=proposals.device, dtype=proposals.dtype)
    dx = torch.diff(torch.cat([zero, proposals[..., 0]], dim=-1), dim=-1)
    dy = torch.diff(torch.cat([zero, proposals[..., 1]], dim=-1), dim=-1)
    dh = wrap_angle(torch.diff(torch.cat([zero, proposals[..., 2]], dim=-1), dim=-1))
    v_mid = torch.sqrt(dx * dx + dy * dy + 1e-12) / dt
    omega = dh / dt
    v_start = init_speed.view(b, 1, 1).expand(b, n, 1)
    accels = []
    for i in range(p):
        a_i = 2.0 * (v_mid[..., i : i + 1] - v_start) / dt
        accels.append(a_i)
        v_start = v_start + a_i * dt
    a = torch.cat(accels, dim=-1)
    return torch.stack([a, omega], dim=-1)


def clamp_controls(controls: torch.Tensor) -> torch.Tensor:
    margin = 1.5
    a = controls[..., 0].clamp(MIN_LON_ACCEL * margin, MAX_LON_ACCEL * margin)
    omega = controls[..., 1].clamp(-MAX_ABS_YAW_RATE * margin, MAX_ABS_YAW_RATE * margin)
    return torch.stack([a, omega], dim=-1)


def direct_comfort_cost(controls: torch.Tensor, speeds: torch.Tensor, past_a: torch.Tensor, past_omega: torch.Tensor, dt: float = 0.5):
    b, n, _, _ = controls.shape
    a = controls[..., 0]
    omega = controls[..., 1]
    a_full = torch.cat([past_a.view(b, 1, 1).expand(b, n, 1), a], dim=-1)
    om_full = torch.cat([past_omega.view(b, 1, 1).expand(b, n, 1), omega], dim=-1)
    lon_jerk = torch.diff(a_full, dim=-1) / dt
    yaw_accel = torch.diff(om_full, dim=-1) / dt
    lat_accel = speeds * omega
    zero = torch.zeros(b, n, 1, device=controls.device, dtype=controls.dtype)
    d_lat = torch.diff(torch.cat([zero, lat_accel], dim=-1), dim=-1) / dt
    mag_jerk = torch.sqrt(lon_jerk * lon_jerk + d_lat * d_lat + 1e-8)

    cost = (
        F.relu(a - MAX_LON_ACCEL).pow(2).sum(-1)
        + F.relu(MIN_LON_ACCEL - a).pow(2).sum(-1)
        + F.relu(omega.abs() - MAX_ABS_YAW_RATE).pow(2).sum(-1)
        + F.relu(lon_jerk.abs() - MAX_ABS_LON_JERK).pow(2).sum(-1)
        + F.relu(yaw_accel.abs() - MAX_ABS_YAW_ACCEL).pow(2).sum(-1)
        + F.relu(lat_accel.abs() - MAX_ABS_LAT_ACCEL).pow(2).sum(-1)
        + F.relu(mag_jerk - MAX_ABS_MAG_JERK).pow(2).sum(-1)
    )
    return cost


def _layer_fusion_q(layer, q, disp, bev, global_tokens, ego, previous_heading):
    """Exact copy of ``DecoderLayer.forward`` up to the local/global/ego fusion.

    The returned tensor is precisely what the native layer passes to
    ``self.self_norm`` and then uses as query/key/value in self-attention:
    ``self_attn(normalized, normalized, normalized)``.  Reproducing this tensor
    for the frozen native 64 proposals gives the correct K/V context; feeding
    the pre-layer input instead silently changes the scoring function.
    """
    b, k, _ = q.shape
    t = layer.num_steps
    path = disp.cumsum(2)
    yaw = headings(path)
    if previous_heading is not None:
        angle = torch.atan2(previous_heading[..., 0], previous_heading[..., 1])
        u = (disp.square().sum(-1) / 0.25**2).clamp(0, 1)
        weight = u.square() * (3 - 2 * u)
        yaw = yaw + weight * torch.atan2((angle - yaw).sin(), (angle - yaw).cos())
    offset = layer.offset(q).reshape(b, k, t, 12, 2).tanh() * q.new_tensor([3.0, 2.0])
    offset = offset + layer.base_offsets
    co, si = yaw.cos()[..., None], yaw.sin()[..., None]
    rotated = torch.stack((offset[..., 0] * co - offset[..., 1] * si, offset[..., 0] * si + offset[..., 1] * co), -1)
    sampled = sample_bev(bev, path[..., None, :] + rotated)
    weight = layer.weights(q).reshape(b, k, t, 12).softmax(-1)
    local = (sampled * weight[..., None]).sum(-2)
    local = layer.local_embed(layer.local_reduce(local).flatten(2))
    context = layer.cross_kv_norm(global_tokens)
    glob, _ = layer.cross(layer.cross_q_norm(q), context, context, need_weights=False)
    q = layer.norms[0](q)
    for norm, gate, value in zip(layer.norms[1:], layer.gates, (local, glob, ego[:, None].expand_as(q))):
        value = norm(value)
        q = q + gate(value).sigmoid() * value
    return q


def _decoder_layer_score_only(layer, q, disp, bev, global_tokens, ego, previous_heading, kv_context, return_traj=False):
    """Score-only forward through one native ``DecoderLayer``.

    ``disp`` is this layer's *input* displacement (for the final layer, the
    layer-1 output trajectory that the native head would score).  ``kv_context``
    is the native layer's post-fusion pre-self-attention tensor for the frozen
    64 proposals, i.e. exactly the K/V the native layer used.  With
    ``return_traj=True`` the updated displacement and heading (what the native
    layer would emit downstream) are returned too, so the emitted trajectory can
    be aligned with the score: ``input_disp + displacement(q_out)``.
    """
    b, k, _ = q.shape
    t = layer.num_steps
    fused = _layer_fusion_q(layer, q, disp, bev, global_tokens, ego, previous_heading)
    q_norm = layer.self_norm(fused)
    kv_norm = layer.self_norm(kv_context)
    q_out = fused + layer.self_attn(q_norm, kv_norm, kv_norm, need_weights=False)[0]
    q_out = q_out + layer.ffn(layer.ffn_norm(q_out))
    if not return_traj:
        return q_out
    disp_out = disp + layer.displacement(q_out).reshape(b, k, t, 2)
    base_yaw = headings(disp_out.cumsum(2))
    base = torch.stack((base_yaw.sin(), base_yaw.cos()), -1)
    raw = layer.heading(q_out).reshape(b, k, t, 2) + base
    norm = raw.norm(dim=-1, keepdim=True)
    heading = torch.where(norm > 1e-6, raw / norm.clamp_min(1e-6), base)
    return q_out, disp_out, heading


def _expected_pdms_from_logits(z_safe, z_im, log_z_base):
    """Exact expected_pdms score using fixed log_z_base for sample-count invariance."""
    log_im = (z_im - log_z_base).clamp(max=0.0)
    corridor = (log_im + 4.0).clamp(max=0.0)
    q = z_safe.sigmoid()
    score = (
        (q[..., 0] + 1e-6).log()
        + (q[..., 1] + 1e-6).log()
        + ((5.0 * q[..., 3] + 5.0 * q[..., 2] + 2.0 * q[..., 4]) / 12.0 + 1e-6).log()
        + 0.01 * log_im
        + 0.2 * corridor
    )
    if z_safe.shape[-1] >= 6:
        score = score + (q[..., 5] + 1e-6).log()
    return score


@torch.no_grad()
def forward_with_context(planner: NavsimPlannerV2A, inputs: dict):
    """Single forward pass that caches BEV, global_tokens, ego, cmd, and per-layer q contexts."""
    bev = planner.encode_bev(inputs)
    head = planner.planner_head
    b = bev.size(0)
    ego_raw = inputs['ego_status']
    command = inputs['command']
    dropped = torch.zeros(b, 1, device=bev.device, dtype=bev.dtype)
    null = torch.zeros_like(dropped)
    ego = head.ego_embed(torch.cat((ego_raw, dropped), -1))
    global_tokens = head.global_downsample(bev).flatten(2).transpose(1, 2)
    y, x = torch.meshgrid(
        torch.arange(16, device=bev.device, dtype=bev.dtype),
        torch.arange(16, device=bev.device, dtype=bev.dtype),
        indexing='ij',
    )
    coords = torch.stack((x, y), -1).reshape(256, 2) / 8 - 15 / 16
    global_tokens = global_tokens + head.global_position(coords)[None]

    disp = head.anchors_64_disp[None].expand(b, -1, -1, -1)
    q = (head.anchor_embed(head.anchors_64_disp.cumsum(1).flatten(1)) + head.proposals.weight)[None].expand(b, -1, -1)

    q_inputs = []
    kv_contexts = []
    layers = []
    heading = None
    for layer in head.layers:
        q_inputs.append(q)
        # Native self-attention K/V: the layer's own post-fusion q, recomputed
        # here from the frozen native inputs (identical arithmetic to layer()).
        kv_contexts.append(_layer_fusion_q(layer, q, disp, bev, global_tokens, ego, heading))
        q, disp, heading = layer(q, disp, bev, global_tokens, ego, heading)
        layers.append(dict(disp=disp, traj=disp.cumsum(2), heading=heading))

    safe = head.safe(q)
    cmd = head.command_norm(head.command_embed(torch.cat((command, null), -1)))[:, None]
    im = head.im(head.im_norm(q) + head.command_gate(cmd).sigmoid() * cmd)[..., 0]
    log_z_base = torch.logsumexp(im, dim=-1, keepdim=True)
    score = _expected_pdms_from_logits(safe, im, log_z_base)
    selected = score.argmax(-1)

    last_traj = layers[-1]['traj']
    last_yaw = torch.atan2(heading[..., 0], heading[..., 1])
    proposals_pose = torch.cat((last_traj, last_yaw[..., None]), dim=-1)  # (B, 64, 8, 3)
    row = torch.arange(b, device=bev.device)
    best_pose = proposals_pose[row, selected]  # (B, 8, 3)

    ctx = dict(
        bev=bev,
        global_tokens=global_tokens,
        ego=ego,
        cmd=cmd,
        q_inputs=q_inputs,
        kv_contexts=kv_contexts,
        layers=layers,
        log_z_base=log_z_base,
        proposals_pose=proposals_pose,
        best_pose=best_pose,
        base_scores=score,
        selected=selected,
    )
    return ctx


def make_native_score_fn(planner: NavsimPlannerV2A, ctx: dict, scorer_variant: str = 'last_layer'):
    """Build a layer-2 input-space reward function from our frozen V2-A head.

    A candidate pose ``(x, y, heading)`` is interpreted exactly as the layer-1
    output trajectory that the native head feeds into its final decoder layer.
    The reward is the native ``expected_pdms`` score at that layer (with the
    frozen 64-proposal K/V and imitation normalizer), and the second returned
    tensor is the final pose the native layer would emit:

        ``disp_out = disp_candidate + layer.displacement(q_out)``
        ``heading_out = layer.heading(q_out)-based unit vector``

    This is the only consistent reading of the trained scorer: ``head.safe`` and
    ``head.im`` were supervised on the final layer's q whose emitted trajectory
    already includes that residual displacement.  Scoring a candidate as a
    layer input and emitting the un-displaced candidate (the old behaviour)
    evaluates one trajectory and drives another.  With this alignment,
    ``score_fn(layer_1_poses)`` reproduces the native per-proposal scores and
    ``score_fn(layer_1_poses)[1]`` reproduces the native final poses.
    """
    if scorer_variant != 'last_layer':
        raise ValueError(f'Unsupported scorer_variant={scorer_variant!r}; only the fixed last_layer scorer is implemented')
    head = planner.planner_head
    layer = head.layers[-1]
    bev = ctx['bev']
    global_tokens = ctx['global_tokens']
    ego = ctx['ego']
    cmd = ctx['cmd']
    q_ref = ctx['q_inputs'][-1]          # native q entering the last layer
    kv_context = ctx['kv_contexts'][-1]  # native last-layer self-attn K/V
    log_z_base = ctx['log_z_base']
    ref_xy = ctx['layers'][-2]['traj']   # native layer-1 output = candidate space
    q_dim = q_ref.shape[-1]

    @torch.no_grad()
    def score_fn(traj: torch.Tensor):
        # traj: (B, N, 8, 3), positions/headings in the layer-1 output space
        b, n, t, _ = traj.shape
        xy = traj[..., :2]
        h = traj[..., 2]
        disp = torch.diff(xy, dim=2, prepend=torch.zeros_like(xy[:, :, :1]))
        hdg_vec = torch.stack((h.sin(), h.cos()), dim=-1)

        # Match each candidate to the nearest native layer-1 proposal so the
        # candidate query stays in distribution; K/V is always the native context.
        dist = (xy[:, :, None] - ref_xy[:, None]).norm(dim=-1).mean(-1)  # (B, N, 64)
        nn_idx = dist.argmin(-1)  # (B, N)
        q_in = torch.gather(q_ref, 1, nn_idx[..., None].expand(-1, -1, q_dim))

        q_out, disp_out, heading = _decoder_layer_score_only(
            layer, q_in, disp, bev, global_tokens, ego, hdg_vec, kv_context, return_traj=True
        )
        safe = head.safe(q_out)
        im = head.im(head.im_norm(q_out) + head.command_gate(cmd).sigmoid() * cmd)[..., 0]
        score = _expected_pdms_from_logits(safe, im, log_z_base)

        out_xy = disp_out.cumsum(2)
        out_yaw = torch.atan2(heading[..., 0], heading[..., 1])
        out_pose = torch.cat((out_xy, out_yaw[..., None]), dim=-1)  # (B, N, 8, 3)
        return score, out_pose

    return score_fn


@torch.no_grad()
def cem_refine(
    score_fn,
    proposals: torch.Tensor,
    init_traj: torch.Tensor,
    init_speed: torch.Tensor,
    past_a: torch.Tensor,
    past_omega: torch.Tensor,
    dt: float = 0.5,
    num_iterations: int = 5,
    num_samples: int = 64,
    num_elites: int = 8,
    alpha: float = 0.7,
    std_floor_a: float = 0.1,
    std_floor_omega: float = 0.025,
    comfort_weight: float = 0.05,
    anchor_weight: float = 0.5,
    init_std_scale: float = 0.5,
    sample_space: str = 'controls',
    seed: int = 2,
    vote: bool = True,
    return_scores: bool = False,
):
    b, _, p, _ = proposals.shape
    device, dtype = proposals.device, proposals.dtype
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    d = 2 if sample_space == 'controls' else 3
    if sample_space == 'controls':
        ctrl_init = proposals_to_controls(proposals, init_speed, dt)
        flat_init = ctrl_init.reshape(b, proposals.shape[1], p * d)
        anchor_flat = proposals_to_controls(init_traj.unsqueeze(1), init_speed, dt).reshape(b, p * d)
        floor = torch.tensor([std_floor_a, std_floor_omega], device=device, dtype=dtype).repeat(p)
    else:
        flat_init = proposals.reshape(b, proposals.shape[1], p * d)
        anchor_flat = init_traj.reshape(b, p * d)
        floor = torch.tensor([0.1, 0.1, 0.01], device=device, dtype=dtype).repeat(p)

    mean = anchor_flat.clone()
    std = torch.maximum(flat_init.std(dim=1, unbiased=False) * init_std_scale, floor.unsqueeze(0))

    def _reward_and_comfort(traj):
        """Reward plus comfort cost evaluated on the *emitted* (projected) poses."""
        sc, out_pose = score_fn(traj)
        if comfort_weight > 0:
            out_ctrl = proposals_to_controls(out_pose, init_speed, dt)
            _, out_speed = bicycle_rollout(out_ctrl, init_speed, dt)
            sc = sc - comfort_weight * direct_comfort_cost(out_ctrl, out_speed, past_a, past_omega, dt)
        return sc, out_pose

    for _ in range(num_iterations):
        eps = torch.randn((b, num_samples, p * d), generator=gen, device=device, dtype=dtype)
        sampled_flat = mean.unsqueeze(1) + eps * std.unsqueeze(1)
        if sample_space == 'controls':
            controls = clamp_controls(sampled_flat.reshape(b, num_samples, p, d))
            traj, _ = bicycle_rollout(controls, init_speed, dt)
            elite_flat = controls.reshape(b, num_samples, p * d)
        else:
            traj = sampled_flat.reshape(b, num_samples, p, d)
            elite_flat = sampled_flat

        sc, _ = _reward_and_comfort(traj)
        if anchor_weight > 0:
            sc = sc - anchor_weight * ((elite_flat - anchor_flat.unsqueeze(1)) ** 2).mean(-1)

        _, elite_idx = torch.topk(sc, num_elites, dim=1)
        elite = torch.gather(elite_flat, 1, elite_idx.unsqueeze(-1).expand(-1, -1, p * d))
        new_mean = elite.mean(dim=1)
        new_std = torch.maximum(elite.std(dim=1, unbiased=False), floor.unsqueeze(0))
        mean = alpha * new_mean + (1.0 - alpha) * mean
        std = alpha * new_std + (1.0 - alpha) * std

    if sample_space == 'controls':
        ctrl_m = clamp_controls(mean.reshape(b, 1, p, d))
        traj_m, _ = bicycle_rollout(ctrl_m, init_speed, dt)
    else:
        traj_m = mean.reshape(b, 1, p, d)

    cem_score, cem_out = _reward_and_comfort(traj_m)
    cem_score = cem_score.squeeze(1)
    if not vote:
        if return_scores:
            raise ValueError('return_scores requires vote=True')
        return cem_out.squeeze(1), torch.ones(b, dtype=torch.bool, device=device)

    anc_score, anc_out = _reward_and_comfort(init_traj.unsqueeze(1))
    anc_score = anc_score.squeeze(1)
    use_cem = cem_score > anc_score
    out = torch.where(use_cem[:, None, None], cem_out.squeeze(1), anc_out.squeeze(1))
    if return_scores:
        return out, use_cem, cem_score, anc_score
    return out, use_cem


def _score_one(item):
    token, cache_file, poses = item
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    with lzma.open(cache_file, 'rb') as stream:
        metric_cache = pickle.load(stream)
    sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.1)
    result = pdm_score(
        metric_cache=metric_cache,
        model_trajectory=Trajectory(poses=poses),
        future_sampling=sampling,
        simulator=PDMSimulator(sampling),
        scorer=PDMScorer(sampling, PDMScorerConfig()),
    )
    row = asdict(result)
    row['token'] = token
    return row


def _load_planner(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    validate_visual_checkpoint(ckpt)
    torch.backends.cuda.matmul.allow_tf32 = ckpt['config'].get('tf32_matmul', True)
    torch.backends.cudnn.allow_tf32 = ckpt['config'].get('tf32_cudnn', True)
    state = ckpt['ema']
    nq = int(state['planner_head.safe.1.2.bias'].shape[0])
    planner = NavsimPlannerV2A(
        ckpt['config']['visual_config'],
        state['planner_head.anchors_64_disp'],
        auxiliary=False,
        scoring_mode='expected_pdms',
        num_quality=nq,
    )
    state = {k: v for k, v in state.items() if not k.startswith('aux_heads.')}
    planner.load_state_dict(state, strict=True)
    planner.to(device).eval()
    return planner


def _past_kinematics(agent_input, device):
    statuses = agent_input.ego_statuses
    curr = statuses[-1]
    init_speed = torch.tensor([float(curr.ego_velocity[0])], device=device, dtype=torch.float32)
    past_a = torch.tensor([float(curr.ego_acceleration[0])], device=device, dtype=torch.float32)
    if len(statuses) >= 2:
        dh = float(statuses[-1].ego_pose[2]) - float(statuses[-2].ego_pose[2])
        dh = float(np.arctan2(np.sin(dh), np.cos(dh)))
        past_omega = torch.tensor([dh / 0.5], device=device, dtype=torch.float32)
    else:
        past_omega = torch.zeros(1, device=device, dtype=torch.float32)
    return init_speed, past_a, past_omega


def run_benchmark_136(args):
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import MetricCacheLoader, SceneLoader

    initialize_guard()
    device = torch.device('cuda', args.local_device)
    torch.cuda.set_device(device)

    split_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    split = yaml.safe_load(split_path.read_text())
    subset_records = balanced_subset(split)
    tokens = [r['token'] for r in subset_records]
    if args.limit > 0:
        tokens = tokens[: args.limit]

    spec = {k: v for k, v in split.items() if not k.startswith('_')}
    spec['tokens'] = tokens
    loader = SceneLoader(
        sensor_blobs_path=Path(os.environ['OPENSCENE_DATA_ROOT']) / 'sensor_blobs/test',
        data_path=Path(os.environ['OPENSCENE_DATA_ROOT']) / 'navsim_logs/test',
        scene_filter=SceneFilter(**spec),
        sensor_config=sensor_config(),
    )
    cache_paths = MetricCacheLoader(args.cache_dir.resolve()).metric_cache_paths
    planner = _load_planner(args.ckpt, device)

    methods = ('baseline', 'bicycle_smooth', 'fixed_toad_ctrl_i5')
    preds = {m: [] for m in methods}
    replaced_cnt = {m: 0 for m in methods}
    diags = {
        'harness_vs_native_pose_xy_m': [],
        'harness_vs_native_pose_yaw_rad': [],
        'score_fn_vs_native_score_abs': [],
        'score_fn_pose_vs_native_xy_m': [],
        'score_fn_pose_vs_native_yaw_rad': [],
        'roundtrip_ade_m': [],
        'roundtrip_fde_m': [],
        'roundtrip_clamped_ade_m': [],
        'roundtrip_clamped_fde_m': [],
    }
    diag_tokens = []
    replaced_flags = []
    proxy_gains = []
    t0 = time.perf_counter()

    for idx, tok in enumerate(tokens, 1):
        agent_input = loader.get_agent_input_from_token(tok)
        inp = {k: v[None].to(device) for k, v in extract_navsim_features(agent_input).items()}
        init_speed, past_a, past_omega = _past_kinematics(agent_input, device)

        ctx = forward_with_context(planner, inp)
        base_pose = ctx['best_pose']  # native selected final pose
        # Candidate space for the fixed scorer: the native layer-1 output poses.
        l1_pose = torch.cat((
            ctx['layers'][1]['traj'],
            torch.atan2(ctx['layers'][1]['heading'][..., 0], ctx['layers'][1]['heading'][..., 1])[..., None],
        ), -1)
        row = torch.arange(1, device=device)
        l1_anchor = l1_pose[row, ctx['selected']]

        # --- implementation-fix diagnostics (before any CEM):
        # 1) harness reproduces the native head; 2) score_fn(layer-1 poses) equals
        # the native per-proposal scores; 3) score_fn emits the native final poses;
        # 4) exact inverse round-trips the native emitted trajectory.
        with torch.no_grad():
            native_head = planner.planner_head(ctx['bev'], inp['ego_status'], inp['command'])
        native_pose = native_head['poses'][0]
        hx = (native_pose[..., :2] - base_pose[0, :, :2]).abs().max().item()
        hy = torch.atan2(
            torch.sin(native_pose[..., 2] - base_pose[0, :, 2]),
            torch.cos(native_pose[..., 2] - base_pose[0, :, 2]),
        ).abs().max().item()

        fn = make_native_score_fn(planner, ctx, scorer_variant='last_layer')
        sc_ref, pose_ref = fn(l1_pose)
        sd = (sc_ref[0] - ctx['base_scores'][0]).abs().max().item()
        px = (pose_ref[0, ..., :2] - ctx['proposals_pose'][0, ..., :2]).abs().max().item()
        py = torch.atan2(
            torch.sin(pose_ref[0, ..., 2] - ctx['proposals_pose'][0, ..., 2]),
            torch.cos(pose_ref[0, ..., 2] - ctx['proposals_pose'][0, ..., 2]),
        ).abs().max().item()

        rt_ctrl = proposals_to_controls(base_pose.unsqueeze(1), init_speed, 0.5)
        rt, _ = bicycle_rollout(rt_ctrl, init_speed, 0.5)
        rtc_ctrl = clamp_controls(rt_ctrl)
        rtc, _ = bicycle_rollout(rtc_ctrl, init_speed, 0.5)
        diag_tokens.append(tok)
        diags['harness_vs_native_pose_xy_m'].append(hx)
        diags['harness_vs_native_pose_yaw_rad'].append(hy)
        diags['score_fn_vs_native_score_abs'].append(sd)
        diags['score_fn_pose_vs_native_xy_m'].append(px)
        diags['score_fn_pose_vs_native_yaw_rad'].append(py)
        diags['roundtrip_ade_m'].append((rt[0, 0, :, :2] - base_pose[0, :, :2]).norm(dim=-1).mean().item())
        diags['roundtrip_fde_m'].append((rt[0, 0, -1, :2] - base_pose[0, -1, :2]).norm().item())
        diags['roundtrip_clamped_ade_m'].append((rtc[0, 0, :, :2] - base_pose[0, :, :2]).norm(dim=-1).mean().item())
        diags['roundtrip_clamped_fde_m'].append((rtc[0, 0, -1, :2] - base_pose[0, -1, :2]).norm().item())

        preds['baseline'].append((tok, str(cache_paths[tok]), base_pose[0].cpu().numpy()))

        # Bicycle smooth only (TOAD ablation #5), now with the exact inverse.
        b_ctrl = clamp_controls(proposals_to_controls(base_pose.unsqueeze(1), init_speed, 0.5))
        b_traj, _ = bicycle_rollout(b_ctrl, init_speed, 0.5)
        preds['bicycle_smooth'].append((tok, str(cache_paths[tok]), b_traj[0, 0].cpu().numpy()))

        out_pose, used, cem_sc, anc_sc = cem_refine(
            fn,
            l1_pose,
            l1_anchor,
            init_speed,
            past_a,
            past_omega,
            num_iterations=5,
            num_samples=64,
            num_elites=8,
            sample_space='controls',
            seed=args.seed,
            vote=True,
            return_scores=True,
        )
        replaced_flags.append(bool(used.item()))
        proxy_gains.append(float((cem_sc - anc_sc).item()))
        replaced_cnt['fixed_toad_ctrl_i5'] += int(used.item())
        preds['fixed_toad_ctrl_i5'].append((tok, str(cache_paths[tok]), out_pose[0].cpu().numpy()))

        if idx % 20 == 0 or idx == len(tokens):
            elapsed = time.perf_counter() - t0
            print(
                f'[TOAD-E2E fixed 136] {idx}/{len(tokens)} ({idx/elapsed:.2f} tok/s, '
                f'mem={torch.cuda.max_memory_allocated(device)/1048576:.0f}MiB, '
                f'score_diff={sd:.2e}, pose_diff={px:.2e}m)',
                flush=True,
            )

    metric_fields = [
        'no_at_fault_collisions',
        'drivable_area_compliance',
        'ego_progress',
        'time_to_collision_within_bound',
        'comfort',
        'driving_direction_compliance',
        'score',
    ]

    def _agg(vals):
        return dict(mean=statistics.fmean(vals), max=max(vals)) if vals else dict(mean=None, max=None)

    diagnostics = {k: _agg(v) for k, v in diags.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'benchmark_136_diagnostics.json').write_text(
        json.dumps(dict(tokens=diag_tokens, **diags), indent=2) + '\n'
    )
    summary = dict(
        count=len(tokens),
        inference_s=time.perf_counter() - t0,
        implementation='fixed_v2: exact native layer-2 self-attn K/V; layer-2 input-space scoring; '
                       'emitted pose = input disp + displacement(q_out); exact bicycle inverse',
        diagnostics=diagnostics,
        results={},
    )
    all_rows = {}
    with ProcessPoolExecutor(max_workers=args.score_workers) as pool:
        for m in methods:
            rows = list(pool.map(_score_one, preds[m], chunksize=8))
            all_rows[m] = rows
            avgs = {f: statistics.fmean(float(r[f]) for r in rows) for f in metric_fields}
            avgs['replaced_rate'] = replaced_cnt[m] / max(len(tokens), 1)
            summary['results'][m] = avgs
            print(
                f'  {m:20s} PDMS={avgs["score"]:.5f} NC={avgs["no_at_fault_collisions"]:.4f} '
                f'DAC={avgs["drivable_area_compliance"]:.4f} EP={avgs["ego_progress"]:.4f} '
                f'TTC={avgs["time_to_collision_within_bound"]:.4f} Comf={avgs["comfort"]:.4f} '
                f'DDC={avgs["driving_direction_compliance"]:.4f} repl={avgs["replaced_rate"]*100:.1f}%',
                flush=True,
            )

    base_score = {r['token']: float(r['score']) for r in all_rows['baseline']}
    fixed_rows = []
    for r, tok, repl, gain in zip(all_rows['fixed_toad_ctrl_i5'], tokens, replaced_flags, proxy_gains):
        if r['token'] != tok:
            raise ValueError(f'Scoring order mismatch for token {tok}')
        fixed_rows.append(dict(
            token=tok,
            replaced=repl,
            proxy_gain=gain,
            baseline_score=base_score[tok],
            fixed_score=float(r['score']),
            delta_pdms=float(r['score']) - base_score[tok],
            nc=float(r['no_at_fault_collisions']),
            dac=float(r['drivable_area_compliance']),
            ep=float(r['ego_progress']),
            ttc=float(r['time_to_collision_within_bound']),
            comfort=float(r['comfort']),
            ddc=float(r['driving_direction_compliance']),
        ))
    replaced = [x for x in fixed_rows if x['replaced']]
    kept = [x for x in fixed_rows if not x['replaced']]

    def _mean(vals):
        return statistics.fmean(vals) if vals else None

    paired = dict(
        replaced_count=len(replaced),
        kept_count=len(kept),
        replaced=dict(
            mean_delta_pdms=_mean([x['delta_pdms'] for x in replaced]),
            mean_proxy_gain=_mean([x['proxy_gain'] for x in replaced]),
            improved=sum(x['delta_pdms'] > 1e-9 for x in replaced),
            worsened=sum(x['delta_pdms'] < -1e-9 for x in replaced),
            unchanged=sum(abs(x['delta_pdms']) <= 1e-9 for x in replaced),
        ),
        kept=dict(
            mean_delta_pdms=_mean([x['delta_pdms'] for x in kept]),
            mean_proxy_gain=_mean([x['proxy_gain'] for x in kept]),
        ),
    )
    if len(replaced) >= 3:
        px = np.asarray([x['proxy_gain'] for x in replaced])
        py = np.asarray([x['delta_pdms'] for x in replaced])
        paired['replaced']['pearson_proxy_gain_vs_delta_pdms'] = float(np.corrcoef(px, py)[0, 1])
    summary['paired_fixed_toad_vs_baseline'] = paired
    (args.out / 'benchmark_136_fixed_toad_per_token.json').write_text(
        json.dumps(fixed_rows, indent=2) + '\n'
    )
    print(json.dumps(paired, indent=2), flush=True)
    print(json.dumps(summary['diagnostics'], indent=2), flush=True)
    (args.out / 'benchmark_136.json').write_text(json.dumps(summary, indent=2) + '\n')


def run_full_shard(args):
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import SceneLoader

    device_proof = initialize_guard()
    device = torch.device('cuda', args.local_device)
    torch.cuda.set_device(device)

    split_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    split = yaml.safe_load(split_path.read_text())
    all_tokens = sorted(split['tokens'])
    shard_tokens = all_tokens[args.shard_idx :: args.num_shards]

    spec = {k: v for k, v in split.items() if not k.startswith('_')}
    spec['tokens'] = shard_tokens
    loader = SceneLoader(
        sensor_blobs_path=Path(os.environ['OPENSCENE_DATA_ROOT']) / 'sensor_blobs/test',
        data_path=Path(os.environ['OPENSCENE_DATA_ROOT']) / 'navsim_logs/test',
        scene_filter=SceneFilter(**spec),
        sensor_config=sensor_config(),
    )
    planner = _load_planner(args.ckpt, device)

    args.out.mkdir(parents=True, exist_ok=True)
    out_trajs = np.zeros((len(shard_tokens), 8, 3), dtype=np.float32)
    base_trajs = np.zeros((len(shard_tokens), 8, 3), dtype=np.float32)
    replaced = 0
    t0 = time.perf_counter()

    for idx, tok in enumerate(shard_tokens, 1):
        agent_input = loader.get_agent_input_from_token(tok)
        inp = {k: v[None].to(device) for k, v in extract_navsim_features(agent_input).items()}
        init_speed, past_a, past_omega = _past_kinematics(agent_input, device)

        ctx = forward_with_context(planner, inp)
        base_pose = ctx['best_pose']
        l1_pose = torch.cat((
            ctx['layers'][1]['traj'],
            torch.atan2(ctx['layers'][1]['heading'][..., 0], ctx['layers'][1]['heading'][..., 1])[..., None],
        ), -1)
        row = torch.arange(1, device=device)
        l1_anchor = l1_pose[row, ctx['selected']]
        fn = make_native_score_fn(planner, ctx, scorer_variant=args.scorer_variant)
        out_pose, used = cem_refine(
            fn,
            l1_pose,
            l1_anchor,
            init_speed,
            past_a,
            past_omega,
            num_iterations=args.cem_iterations,
            num_samples=args.cem_samples,
            num_elites=max(args.cem_samples // 8, 1),
            sample_space=args.sample_space,
            seed=args.seed,
            vote=True,
        )
        t_np = out_pose[0].cpu().numpy().astype(np.float32)
        b_np = base_pose[0].cpu().numpy().astype(np.float32)
        if not np.isfinite(t_np).all():
            raise FloatingPointError(f'Nonfinite TOAD-E2E trajectory on token {tok}')
        out_trajs[idx - 1] = t_np
        base_trajs[idx - 1] = b_np
        replaced += int(used.item())

        if idx == 10 or idx % 50 == 0 or idx == len(shard_tokens):
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta = (len(shard_tokens) - idx) / max(rate, 1e-6)
            mem = torch.cuda.max_memory_allocated(device) / (1024**2)
            prog = dict(
                shard=args.shard_idx,
                num_shards=args.num_shards,
                done=idx,
                total=len(shard_tokens),
                replaced=replaced,
                elapsed_s=elapsed,
                tokens_per_s=rate,
                eta_s=eta,
                max_mem_mib=mem,
            )
            (args.out / f'progress_shard_{args.shard_idx}.json').write_text(json.dumps(prog, indent=2) + '\n')
            print(
                f'[TOAD-E2E s{args.shard_idx}] {idx}/{len(shard_tokens)} '
                f'({rate:.2f} tok/s, ETA {eta/60:.1f}m, repl={replaced}/{idx}, mem={mem:.0f}MiB)',
                flush=True,
            )

    np.savez_compressed(
        args.out / f'shard_{args.shard_idx}.npz',
        tokens=np.asarray(shard_tokens),
        trajectories=out_trajs,
        base_trajectories=base_trajs,
        replaced=np.int64(replaced),
        device_proof=json.dumps(device_proof),
    )
    print(f'[TOAD-E2E s{args.shard_idx}] DONE in {time.perf_counter() - t0:.1f}s', flush=True)


def run_merge_score(args):
    from navsim.common.dataloader import MetricCacheLoader

    cache_paths = MetricCacheLoader(args.cache_dir.resolve()).metric_cache_paths
    tokens, trajs = [], []
    total_replaced = 0
    for s in range(args.num_shards):
        d = np.load(args.out / f'shard_{s}.npz', allow_pickle=True)
        tokens.extend([str(t) for t in d['tokens'].tolist()])
        trajs.append(d['trajectories'].astype(np.float32))
        total_replaced += int(d['replaced'])
    trajs = np.concatenate(trajs, axis=0)
    if len(set(tokens)) != len(tokens):
        raise ValueError('Duplicate tokens across TOAD-E2E shards')
    order = np.argsort(tokens)
    tokens = [tokens[i] for i in order]
    trajs = trajs[order]
    work = [(tok, str(cache_paths[tok]), trajs[i]) for i, tok in enumerate(tokens)]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.score_workers) as pool:
        rows = list(pool.map(_score_one, work, chunksize=32))
    elapsed = time.perf_counter() - t0

    metric_fields = [
        'no_at_fault_collisions',
        'drivable_area_compliance',
        'ego_progress',
        'time_to_collision_within_bound',
        'comfort',
        'driving_direction_compliance',
        'score',
    ]
    averages = {f: statistics.fmean(float(r[f]) for r in rows) for f in metric_fields}
    csv_path = args.out / 'navtest_toad_e2e.csv'
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['token', 'valid', *metric_fields])
        w.writeheader()
        for r in rows:
            w.writerow(dict(token=r['token'], valid='True', **{k: r[k] for k in metric_fields}))
        w.writerow(dict(token='average', valid='True', **averages))

    summary = dict(
        count=len(rows),
        replaced=total_replaced,
        replaced_rate=total_replaced / max(len(rows), 1),
        implementation='fixed_v2: exact native layer-2 self-attn K/V; layer-2 input-space scoring; '
                       'emitted pose = input disp + displacement(q_out); exact bicycle inverse',
        scorer_variant=args.scorer_variant,
        cem_iterations=args.cem_iterations,
        cem_samples=args.cem_samples,
        sample_space=args.sample_space,
        score_elapsed_s=elapsed,
        averages=averages,
        csv=str(csv_path),
    )
    (args.out / 'verified.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('benchmark_136', 'full_shard', 'merge_score'), default='full_shard')
    p.add_argument('--ckpt', type=Path, default=Path('work_dirs/e2e/navsim_base_train/epoch_8.pth'))
    p.add_argument('--cache-dir', type=Path, default=Path('work_dirs/navsim/metric_cache/navtest'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=4)
    p.add_argument('--local-device', type=int, default=0)
    p.add_argument('--scorer-variant', choices=('last_layer',), default='last_layer')
    p.add_argument('--sample-space', choices=('controls', 'traj'), default='controls')
    p.add_argument('--cem-iterations', type=int, default=5)
    p.add_argument('--cem-samples', type=int, default=64)
    p.add_argument('--score-workers', type=int, default=16)
    p.add_argument('--seed', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    if args.mode == 'benchmark_136':
        run_benchmark_136(args)
    elif args.mode == 'full_shard':
        run_full_shard(args)
    else:
        run_merge_score(args)


if __name__ == '__main__':
    main()
