"""V4 and V4-L opt-in mixed step. Existing training entrypoints stay unchanged."""

import torch
import torch.nn.functional as F

from mmdet3d.models.fbbev.planner_head import navsim_v4_planner_head as head
from env.e2e.v4_1.losses import pair_loss
from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling


@torch.no_grad()
def ttc_seconds(poses, labels, ego):
    """Earliest collision lead over candidate knots, in 0.5 s steps up to 1 s.

    Use constant ego velocity and heading from each knot, and actual future
    boxes at the extrapolated timestamp. Infinity means no observed hit.
    This training label does not implement the official NAVSIM scorer.
    """
    poses = poses.detach().float()
    batch, modes = poses.shape[:2]
    knots = torch.cat([poses.new_zeros(batch, modes, 1, 3), poses[:, :, :-1]], dim=2)
    v0 = ego[:, None, None, :2].float().expand(-1, modes, 1, -1)
    velocities = torch.cat([v0, head.velocity(poses)[:, :, :-1]], dim=2)
    boxes = labels["future_boxes"].float().transpose(1, 2)[:, None]
    valid = labels["future_valid"].bool().transpose(1, 2)[:, None]
    valid = valid & torch.isfinite(boxes).all(-1) & (boxes[..., 2:4] > 0).all(-1)
    result = poses.new_full((batch, modes), torch.inf)
    for steps in (2, 1):
        dt = steps * 0.5
        n = poses.shape[2] - steps + 1
        xy = knots[:, :, :n, :2] + dt * velocities[:, :, :n]
        circles, _ = head.body_circles(xy, head.GEOMETRY, knots[:, :, :n, 2])
        distances = head.box_distance(circles.unsqueeze(-2), boxes[:, :, steps - 1 :].unsqueeze(-3))
        hit = ((distances < 0).any(-2) & valid[:, :, steps - 1 :]).any((2, 3))
        result.masked_fill_(hit, dt)
    return result


def masked_losses(model, pred, labels, ego, *, syn_imi=False, third_target="headway"):
    if syn_imi is not False:
        raise ValueError("SimScale imitation supervision is disabled")
    syn, valid = labels["is_synthetic"], labels["depth_valid"]
    if (
        syn.dtype != torch.bool
        or valid.dtype != torch.bool
        or syn.shape != (len(ego),)
        or valid.shape != syn.shape
        or (syn & valid).any()
    ):
        raise ValueError("Invalid supervision masks")
    real = ~syn
    depth = pred["depth"]
    if isinstance(depth, tuple):
        d = (
            model.compute_depth_loss(
                labels["gt_depth_front"][valid],
                labels["gt_depth_other"][valid],
                tuple(t[valid].float() for t in depth),
            )
            if valid.any()
            else sum(t[valid].sum() for t in depth)
        )
    else:
        d = (
            model.compute_depth_loss(labels["gt_depth"][valid], depth[valid])
            if valid.any()
            else depth[valid].sum()
        )
    raw = dict(depth=d / model.depth_net.loss_depth_weight)
    # Use exactly the existing three-channel V4 geometric scorer (including pair ranking).
    last = pred["layers"][-1]
    y = head.geometric_targets(last, labels, ego)
    if third_target == "ttc":
        # Keep one meaning per channel across real and synthetic examples.
        y[..., 2] = y[..., 1].bool() & torch.isinf(ttc_seconds(last["traj_8"], labels, ego))
    elif third_target != "headway":
        raise ValueError(third_target)
    z = pred["z_safe"].float()
    bce = F.binary_cross_entropy_with_logits(z, y.clamp_min(0), reduction="none").masked_fill(y < 0, 0.).sum(-1).mean()
    pair = sum(pair_loss(z[..., i], y[..., i]) for i in range(3)) / 3.0
    im = pred["z_im"][real].float()
    # No ADE, imitation suppression, pseudo assignment or control prior on synthetic rows.
    if real.any():
        lab = {k: v[real] for k, v in labels.items()}
        layers = [{k: v[real] for k, v in layer.items()} for layer in pred["layers"]]
        real_pred = dict(layers=layers, traj_8_init=pred["traj_8_init"][real])
        # Geometry potentials in V4 also reference the human target.
        raw.update(head.generation_losses(real_pred, lab))
        ade = (
            (layers[-1]["traj_8"].detach()[..., :2] - lab["target"][:, None, :, :2])
            .norm(dim=-1)
            .mean(-1)
        )
        imit = -((-ade.square() / 0.5).softmax(-1) * im.log_softmax(-1)).sum(-1).mean()
        suppress = (-torch.log(1.0 - im.softmax(-1) + 1e-6) * (y[real, ..., :2] == 0).any(-1)).mean()
        imi = imit + 0.25 * suppress
    else:
        imi = im.sum()
        zero = last["traj_8"][real].sum()
        raw["rec"] = raw["veh"] = raw["smooth"] = zero
        # V4 generation_losses performs one road count reduction per layer.
        # Empty real ranks must participate in the same collectives.
        raw["road"] = sum(head.global_mean(zero, zero.detach(), 1e-6) for _ in pred["layers"])
    raw["scorer"] = bce + 0.5 * pair + imi
    return raw


def training_forward(net, batch, labels, weights, *, syn_imi=False, third_target="headway"):
    model = getattr(net, "module", net)
    with DeterministicSampling():
        pred = net(batch, return_details=True)
        losses = masked_losses(
            model, pred, labels, batch["ego_status"], syn_imi=syn_imi, third_target=third_target
        )
        return sum(losses[k] * float(v) for k, v in weights.items()), losses, pred
