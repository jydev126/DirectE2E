"""V4 Scorer supervision only. No candidate masks or gradients into RK2."""
import torch
import torch.nn.functional as F

from .navsim_v4_planner_head import geometric_targets, scorer_loss
from .physical_potential_losses import global_mean, pair_loss


@torch.no_grad()
def progress_targets(poses, target, rho=1.):
    """Project [B,K,T,xy(h)] on the ego-origin GT polyline, in metres.

    P0 nearest segment and contiguous valid prefix, with an additional
    oscillation guard for alternating lateral offsets within the corridor.
    """
    if not 0 < rho <= 1:
        raise ValueError('rho must be in (0,1]')
    gt = target[..., :2].float()
    start = F.pad(gt[:, :-1], (0, 0, 1, 0))
    delta = gt - start
    length = delta.norm(dim=-1)
    station = length.cumsum(-1)
    d_gt = station[:, -1]
    direction = delta / length.clamp_min(1.e-12)[..., None]
    rel = poses[..., None, :2].float() - start[:, None, None]
    unit = direction[:, None, None]
    along = (rel * unit).sum(-1).clamp_min(0)
    projected = torch.minimum(along, length[:, None, None])
    error = (rel - projected[..., None] * unit).square().sum(-1)
    valid = length[:, None, None] > 1.e-9
    best = error.masked_fill(~valid, torch.inf).argmin(-1, keepdim=True)

    def nearest(a):
        return a.gather(-1, best).squeeze(-1)

    s = nearest((station - length)[:, None, None] + projected)
    dx, dy = rel.unbind(-1)
    ux, uy = unit.unbind(-1)
    lateral = nearest(dx * uy - dy * ux)
    yaw = poses[..., 2:3].float()
    aligned = nearest(yaw.cos() * ux + yaw.sin() * uy) >= .5
    # P0: discard everything from the first departure. A later return cannot
    # earn more credit, and reversing to a lower final station still counts.
    inside = (lateral.abs() <= 2.5) & aligned
    prefix = (~inside).long().cumsum(-1) == 0
    end = prefix.sum(-1, keepdim=True)
    last = s.gather(-1, (end - 1).clamp_min(0)).squeeze(-1)
    d_pred = torch.minimum(last, s[..., -1]).clamp_min(0) * (end.squeeze(-1) > 0)
    # A small-amplitude slalom can remain inside the P0 corridor. Penalize
    # repeated lateral reversals, never the arc length of the candidate.
    step = torch.diff(lateral, dim=-1)
    reversal = torch.minimum(step[..., 1:].abs(), step[..., :-1].abs())
    swings = ((step[..., 1:] * step[..., :-1] < 0) & (reversal > 1.)).sum(-1)
    d_pred = d_pred * torch.exp(-.4 * (swings - 1).clamp_min(0).float())
    fraction = d_pred / (rho * d_gt[:, None]).clamp_min(1.e-6)
    y = torch.where(d_gt[:, None] <= 2., 1., fraction.clamp(0, 1))
    return dict(target_prog=y, D_pred=d_pred, D_GT=d_gt)


def progress_loss(pred, target, rho):
    y = progress_targets(pred['layers'][-1]['traj_8'], target, rho)['target_prog']
    return F.binary_cross_entropy_with_logits(pred['z_prog'].float(), y)


def safety_bce(z, y, eps):
    if not 0 <= eps < 1:
        raise ValueError('invalid safety smoothing')
    return F.binary_cross_entropy_with_logits(z, y * (1. - eps), reduction='none').sum(-1).mean()


def margin_loss(z, y, margin):
    # Rows are safe, columns unsafe. Match the V4 per-mixed-frame DDP reduction.
    pos = y.unsqueeze(2) > y.unsqueeze(1)
    count = pos.sum((1, 2))
    penalty = F.relu(margin - (z.unsqueeze(2) - z.unsqueeze(1)))
    means = (penalty * pos).sum((1, 2)) / count.clamp_min(1)
    return global_mean(means.sum(), (count > 0).sum())


def safety_imitation_loss(pred, labels, ego, cfg):
    eps = cfg['unilateral_label_smooth_eps']
    if not cfg['use_margin_ranking'] and not eps:
        return scorer_loss(pred, labels, ego)
    last = pred['layers'][-1]
    y = geometric_targets(last, labels, ego)
    z, im = pred['z_safe'].float(), pred['z_im'].float()
    bce = safety_bce(z, y, eps)
    if cfg['use_margin_ranking']:
        pair = sum(margin_loss(z[..., i], y[..., i], cfg['pair_margin']) for i in range(3)) / 3.
    else:
        pair = sum(pair_loss(z[..., i], y[..., i]) for i in range(3)) / 3.
    ade = (last['traj_8'].detach()[..., :2] - labels['target'][:, None, :, :2]).norm(dim=-1).mean(-1)
    imit = -((-ade.square() / (2. * .5**2)).softmax(-1) * im.log_softmax(-1)).sum(-1).mean()
    suppress = (-torch.log(1. - im.softmax(-1) + 1.e-6) * (y[..., :2] == 0).any(-1)).mean()
    return bce + .5 * pair + imit + .25 * suppress
