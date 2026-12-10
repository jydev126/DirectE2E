"""Generator + decoupled GTRS-style trajectory scorer (planning-only, no detection/segmentation).

Adapted from NVlabs/GTRS ``gtrs_dense`` (HydraTrajHead + hydra_kd_imi_agent_loss_dropout):
- trajectory tokens come from an MLP over the full pose sequence, attend to BEV tokens through a
  transformer decoder, are summed with an ego-status encoding and read out by one head per
  sub-metric plus an imitation head;
- generator proposals are scored as an extra vocabulary (GTRS ``eval_dp_proposals``); training
  additionally mixes in static anchors and perturbed proposals as a randomized vocabulary.

Deviations kept deliberately small for this project:
- candidate trajectories are detached (the scorer never moves proposal coordinates), while the
  BEV is NOT detached so scorer losses supervise the purely visual BEV;
- candidate tokens do not self-attend, so a trajectory's score does not depend on which other
  candidates (training negatives vs. inference proposals) share the set;
- each token also samples the BEV under its own footprint (fixed offsets, no learned offsets),
  giving spatially localized scorer gradients into the BEV.
"""
import torch
from torch import nn

from .mmp_geometry import headings, sample_bev
from .navsim_mmp_head import NavsimMMPHeadV2A, mlp, score_proposals


class _ScorerLayer(nn.Module):
    """Pre-norm cross-attention (trajectory token -> BEV tokens) + FFN, no candidate self-attention."""

    def __init__(self, d_model, nhead, d_ffn):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = mlp(d_model, d_ffn, d_model)

    def forward(self, x, memory):
        kv = self.kv_norm(memory)
        x = x + self.cross(self.q_norm(x), kv, kv, need_weights=False)[0]
        return x + self.ffn(self.ffn_norm(x))


class GTRSScorer(nn.Module):
    def __init__(self, num_steps, num_quality, command_dim, d_model=256, nhead=8, nlayers=3, d_ffn=1024):
        super().__init__()
        self.num_steps = int(num_steps)
        # Vehicle-frame footprint probes relative to the rear-axle path point (x forward, y left).
        x, y = torch.meshgrid(torch.tensor([-0.5, 1.5, 3.5]), torch.tensor([-1.0, 0.0, 1.0]), indexing='ij')
        self.register_buffer('probe_offsets', torch.stack((x, y), -1).reshape(9, 2))
        self.traj_embed = mlp(self.num_steps * 4, d_ffn, d_model)
        self.local_reduce = nn.Linear(256, 32)
        self.local_embed = nn.Sequential(nn.Linear(self.num_steps * 9 * 32, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.global_downsample = nn.Sequential(*[
            layer for _ in range(3) for layer in
            (nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU())])
        self.global_position = nn.Linear(2, d_model)
        self.layers = nn.ModuleList([_ScorerLayer(d_model, nhead, d_ffn) for _ in range(nlayers)])
        self.ego_embed = mlp(5, 128, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.metric_heads = nn.ModuleList([mlp(d_model, d_model, 1) for _ in range(int(num_quality))])
        self.command_embed = mlp(int(command_dim) + 1, 128, d_model)
        self.command_norm = nn.LayerNorm(d_model)
        self.command_gate = nn.Linear(d_model, d_model)
        self.im = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU(),
                                nn.Linear(d_model, 1))

    def forward(self, bev, traj, yaw, ego_input, command_input):
        """bev [B,256,128,128] (with grad), traj [B,K,T,2] and yaw [B,K,T] (detached)."""
        b, k, t, _ = traj.shape
        co, si = yaw.cos(), yaw.sin()
        tokens = self.traj_embed(torch.stack((traj[..., 0], traj[..., 1], si, co), -1).flatten(2))
        off = self.probe_offsets
        probes = traj[..., None, :] + torch.stack(
            (off[:, 0] * co[..., None] - off[:, 1] * si[..., None],
             off[:, 0] * si[..., None] + off[:, 1] * co[..., None]), -1)
        local = self.local_reduce(sample_bev(bev, probes))  # [B,K,T,9,32]
        tokens = tokens + self.local_embed(local.flatten(2))
        memory = self.global_downsample(bev).flatten(2).transpose(1, 2)
        gy, gx = torch.meshgrid(torch.arange(16, device=bev.device, dtype=bev.dtype),
                                torch.arange(16, device=bev.device, dtype=bev.dtype), indexing='ij')
        memory = memory + self.global_position(torch.stack((gx, gy), -1).reshape(256, 2) / 8 - 15 / 16)[None]
        for layer in self.layers:
            tokens = layer(tokens, memory)
        feat = self.out_norm(tokens) + self.ego_embed(ego_input)[:, None]
        z_safe = torch.cat([head(feat) for head in self.metric_heads], -1)
        cmd = self.command_norm(self.command_embed(command_input))[:, None]
        z_im = self.im(feat + self.command_gate(cmd).sigmoid() * cmd)[..., 0]
        return z_safe, z_im


class NuScenesGTRSHead(NavsimMMPHeadV2A):
    """Three-layer 64-proposal generator (unchanged) + decoupled GTRS scorer."""

    def __init__(self, anchors_64_disp, scoring_mode='expected_pdms', command_dim=3, num_quality=6, scorer_cfg=None):
        super().__init__(anchors_64_disp, scoring_mode=scoring_mode, command_dim=command_dim, num_quality=num_quality)
        # The generator no longer scores itself; drop its coupled heads so DDP sees no unused parameters.
        for name in ('safe', 'command_embed', 'command_norm', 'command_gate', 'im_norm', 'im'):
            delattr(self, name)
        cfg = dict(scorer_cfg or {})
        self.num_static_neg = int(cfg.get('num_static_neg', 32))
        self.num_perturb_neg = int(cfg.get('num_perturb_neg', 32))
        self.perturb_long = float(cfg.get('perturb_long_scale', 0.5))
        self.perturb_lat = float(cfg.get('perturb_lat_std', 1.5))
        self.scorer = GTRSScorer(
            self.num_steps, num_quality, command_dim,
            d_model=256, nhead=int(cfg.get('nhead', 8)), nlayers=int(cfg.get('layers', 3)), d_ffn=int(cfg.get('d_ffn', 1024)),
        )

    @torch.no_grad()
    def _negatives(self, traj, yaw):
        """Static anchors (shared random subset, GTRS vocab-dropout style) + perturbed proposals."""
        b, k, t, _ = traj.shape
        extra_traj, extra_yaw = [], []
        if self.num_static_neg > 0:
            idx = torch.randperm(self.anchors_64_disp.size(0), device=traj.device)[: self.num_static_neg]
            static = self.anchors_64_disp[idx].cumsum(1)[None].expand(b, -1, -1, -1)
            extra_traj.append(static)
            extra_yaw.append(headings(static))
        if self.num_perturb_neg > 0:
            pick = torch.rand(b, k, device=traj.device).argsort(-1)[:, : self.num_perturb_neg]
            base = torch.gather(traj, 1, pick[..., None, None].expand(-1, -1, t, 2))
            base_yaw = torch.gather(yaw, 1, pick[..., None].expand(-1, -1, t))
            scale = 1.0 + (torch.rand(b, self.num_perturb_neg, 1, 1, device=traj.device) * 2 - 1) * self.perturb_long
            ramp = torch.arange(1, t + 1, device=traj.device, dtype=traj.dtype) / t
            lat = torch.randn(b, self.num_perturb_neg, 1, device=traj.device) * self.perturb_lat * ramp
            normal = torch.stack((-base_yaw.sin(), base_yaw.cos()), -1)
            pert = base * scale + normal * lat[..., None]
            extra_traj.append(pert)
            extra_yaw.append(headings(pert))
        return extra_traj, extra_yaw

    def forward(self, bev, ego_status, command):
        b = bev.size(0)
        ego = ego_status.clone()
        dropped = torch.zeros(b, 1, device=bev.device, dtype=bev.dtype)
        null = torch.zeros_like(dropped)
        if self.training:
            dropped = (torch.rand_like(dropped) < .4).to(bev)
            noise = torch.randn_like(ego) * ego.new_tensor([.2, .2, .15, .15])
            ego = (ego + noise) * (1 - dropped)
            null = (torch.rand_like(null) < .4).to(bev)
            command = command * (1 - null)
        ego_input = torch.cat((ego, dropped), -1)
        command_input = torch.cat((command, null), -1)
        ego_feat = self.ego_embed(ego_input)
        global_tokens = self.global_downsample(bev).flatten(2).transpose(1, 2)
        y, x = torch.meshgrid(torch.arange(16, device=bev.device, dtype=bev.dtype),
                              torch.arange(16, device=bev.device, dtype=bev.dtype), indexing='ij')
        coords = torch.stack((x, y), -1).reshape(256, 2) / 8 - 15 / 16
        global_tokens = global_tokens + self.global_position(coords)[None]
        disp = self.anchors_64_disp[None].expand(b, -1, -1, -1)
        q = (self.anchor_embed(self.anchors_64_disp.cumsum(1).flatten(1)) + self.proposals.weight)[None].expand(b, -1, -1)
        layers = []
        heading = None
        for layer in self.layers:
            q, disp, heading = layer(q, disp, bev, global_tokens, ego_feat, heading)
            layers.append(dict(disp=disp, traj=disp.cumsum(2), heading=heading))

        # Gradient isolation: proposals are detached, BEV is not.
        gen_traj = layers[-1]['traj'].detach()
        gen_yaw = torch.atan2(heading[..., 0], heading[..., 1]).detach()
        cand_traj, cand_yaw = [gen_traj], [gen_yaw]
        if self.training:
            extra_traj, extra_yaw = self._negatives(gen_traj, gen_yaw)
            cand_traj += extra_traj
            cand_yaw += extra_yaw
        cand_traj = torch.cat(cand_traj, 1)
        cand_yaw = torch.cat(cand_yaw, 1)
        z_safe_all, z_im_all = self.scorer(bev, cand_traj, cand_yaw, ego_input, command_input)

        k = gen_traj.size(1)
        safe, im = z_safe_all[:, :k], z_im_all[:, :k]
        score = score_proposals(safe, im, layers[-1]['disp'].detach(), mode=self.scoring_mode)
        selected = score.argmax(-1)
        row = torch.arange(b, device=bev.device)
        xy = layers[-1]['traj'][row, selected]
        vector = heading[row, selected]
        poses = torch.cat((xy, torch.atan2(vector[..., 0], vector[..., 1])[..., None]), -1)
        return dict(
            poses=poses, layers=layers, z_safe=safe, z_im=im, score=score, selected=selected,
            cand_traj=cand_traj, cand_yaw=cand_yaw, cand_z_safe=z_safe_all, cand_z_im=z_im_all, num_gen=k,
        )
