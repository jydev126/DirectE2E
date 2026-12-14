"""V3-A: planner-space supervision from rear-axle geometry only (FP32)."""
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .mmp_geometry import body_circles
from .navsim_losses import GEOMETRY, RADIUS, _batched_distill


def chomp(d, eps):
    d = d.float()
    eps = torch.as_tensor(eps, dtype=d.dtype, device=d.device)
    safe = eps.clamp_min(1e-4)
    quad = .5 * (d - safe).square() / safe
    lin = -d + .5 * safe
    positive = torch.where(d < 0, lin, torch.where(d < safe, quad, torch.zeros_like(d)))
    return torch.where(eps > 1e-4, positive, F.relu(-d))


def relative_cost(d, gt, base):
    ref = gt.detach()
    return chomp(d - ref.clamp_max(0), ref.clamp(0, base))


def box_distance(points, boxes, radius=RADIUS):
    """Broadcastable xy and cached (cx, cy, full length, full width, yaw)."""
    boxes = boxes.float()
    dx, dy = (points.float() - boxes[..., :2]).unbind(-1)
    cs, sn = boxes[..., 4].cos(), boxes[..., 4].sin()
    u = (dx * cs + dy * sn).abs() - boxes[..., 2] * .5
    v = (dy * cs - dx * sn).abs() - boxes[..., 3] * .5
    outer = (F.relu(u).square() + F.relu(v).square() + 1e-8).sqrt() - 1e-4
    return outer + torch.maximum(u, v).clamp_max(0) - radius


def road_distance(centers, labels):
    x, y = centers.unbind(-1)
    mask = ((x >= -19.875) & (x <= 51.875) & (y >= -35.875) & (y <= 35.875)
            & labels['has_valid_map'][:, None, None, None].bool())
    grid = (centers - centers.new_tensor([-20., -36.])) / 36. - 1.
    values = F.grid_sample(labels['sdf'][:, None].float(), grid.reshape(len(grid), -1, 1, 2),
                           mode='bilinear', padding_mode='border', align_corners=False)
    return values.reshape_as(x) - RADIUS, mask


def velocity(poses):
    p = poses[..., :2].float()
    return torch.diff(p, dim=2, prepend=torch.zeros_like(p[:, :, :1])) / .5


def distances(poses, labels, evaluation=False):
    """Shapes after batch and mode: road [T,C], col [T,C,A], hw [T,A]."""
    poses = poses.float()
    centers, _ = body_circles(poses[..., :2], GEOMETRY, poses[..., 2])
    road, valid = road_distance(centers, labels)
    boxes = labels['future_boxes'].float().transpose(1, 2)[:, None]
    good = (labels['future_valid'].bool().transpose(1, 2)[:, None] & torch.isfinite(boxes).all(-1)
            & (boxes[..., 2:4] > 0).all(-1))
    boxes = torch.where(good[..., None], boxes, 0.)
    v = velocity(poses)
    speed = v.norm(dim=-1, keepdim=True)
    if evaluation:
        shift = torch.where(speed < .5, 0., v * .8)
    else:
        shift = v * (.5 * 12. / speed.clamp_min(12.))
    probe = centers[..., -1, :] + shift
    col = box_distance(centers.unsqueeze(-2), boxes.unsqueeze(-3))
    hw = box_distance(probe.unsqueeze(-2), boxes)
    return road, valid, col, hw, good


@torch.no_grad()
def references(gt, labels):
    road, valid, col, hw, good = distances(gt[:, None], labels)
    # An unknown GT step cannot establish an intrusion. Use the base margin.
    road = road.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
    return road, col.amin(-2, keepdim=True), hw, good


@torch.no_grad()
def geometric_targets(poses, labels, ego_status):
    road, valid, col, hw, good = distances(poses.detach(), labels, evaluation=True)
    y_road = ~((road < 0) & valid).any((2, 3))
    y_col = ~((col < 0) & good.unsqueeze(-2)).any((2, 3, 4))
    stopped = ego_status[:, :2].float().norm(dim=-1, keepdim=True) < .5
    y_hw = y_col & (stopped | ~((hw < 0) & good).any((2, 3)))
    return torch.stack((y_road, y_col, y_hw), -1).float()


def global_mean(numerator, denominator, eps=0.):
    """Local contribution scaled for DDP's gradient average, including empty ranks."""
    count = denominator.detach().to(numerator).clone()
    world = 1
    if dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(count)
    return numerator * world / (count + eps if eps else count.clamp_min(1))


def potentials(poses, labels, ref):
    road, valid, col, hw, good = distances(poses, labels)
    gt_road, gt_col, gt_hw, _ = ref
    cr = relative_cost(road, gt_road, .5)
    road_loss = global_mean((cr * valid).sum(), valid.sum(), 1e-6)
    cc = relative_cost(col, gt_col, .4).amax(-2)
    ch = relative_cost(hw, gt_hw, .5)
    return road_loss, (cc * good).sum(-1).mean(), (ch * good).sum(-1).mean()


def kinematics(poses, ego_status):
    v = velocity(poses)
    v0 = ego_status[:, None, None, :2].float().expand(-1, poses.size(1), 1, -1)
    a = torch.diff(v, dim=2, prepend=v0) / .5
    # j is defined on steps 2..8 only. Its contribution at t=1 is exactly zero.
    jerk = F.pad(torch.diff(a, dim=2).norm(dim=-1) / .5, (1, 0))
    excess = F.relu(a.norm(dim=-1) - 4.).square() + F.relu(jerk - 4.).square()
    return v, jerk, excess


def smoothness(poses, ego_status):
    poses = poses.float()
    v, jerk, excess = kinematics(poses, ego_status)
    yaw = poses[..., 2]
    diff = torch.diff(yaw, dim=2, prepend=torch.zeros_like(yaw[:, :, :1]))
    rate = torch.atan2(diff.sin(), diff.cos()) / .5
    kin = excess + .05 * jerk.square() + F.relu(rate.abs() - .8).square()
    speed = v.norm(dim=-1)
    dot = (v[..., 0] * yaw.cos() + v[..., 1] * yaw.sin()) / (speed + 1e-6)
    return (kin + (speed > 1.) * (1. - dot.clamp(-1., 1.))).mean()


def reconstruction(layers, gt, labels):
    """Preserve V2-A's WTA, Hungarian exclusion, layer and per-example weighting."""
    xy = gt[..., :2]
    disp = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    heading = torch.stack((gt[..., 2].sin(), gt[..., 2].cos()), -1)
    rows = torch.arange(len(gt), device=gt.device)
    winners = []
    reg = gt.new_zeros(len(gt))
    for w, layer in zip((.25, .5, 1.), layers):
        k = (layer['traj'].detach() - xy[:, None]).norm(dim=-1).mean(-1).argmin(-1)
        winners.append(k)
        reg = reg + w * ((layer['disp'][rows, k] - disp).abs().mean((1, 2))
                         + .5 * (layer['traj'][rows, k] - xy).abs().mean((1, 2))
                         + .5 * F.smooth_l1_loss(layer['heading'][rows, k], heading,
                                                reduction='none').mean((1, 2)))
    pseudo = _batched_distill(layers, torch.stack(winners), labels['pseudo'], labels['pseudo_valid'])
    return ((5. * reg + 1.5 * pseudo) * labels['sample_weight']).mean()


def generation_losses(layers, labels, ego_status):
    gt = labels['target'].float()
    ref = references(gt, labels)
    terms = []
    for layer, weight in zip(layers, (.2, .4, 1.)):
        poses = layer['poses']
        road, col, hw = potentials(poses, labels, ref)
        terms.append(torch.stack((road, col + .5 * hw, smoothness(poses, ego_status))) * weight)
    road, veh, smooth = (sum(terms) / 1.6).unbind()
    return dict(rec=reconstruction(layers, gt, labels), road=road, veh=veh, smooth=smooth)


def pair_loss(z, y):
    pos = y.unsqueeze(2) > y.unsqueeze(1)
    count = pos.sum((1, 2))
    loss = F.softplus(z.unsqueeze(1) - z.unsqueeze(2)) * pos
    return global_mean((loss.sum((1, 2)) / count.clamp_min(1)).sum(), (count > 0).sum())


def scorer_loss(pred, labels, ego_status):
    poses = pred['layers'][-1]['poses'].detach()
    z, im = pred['z_safe'].float(), pred['z_im'].float()
    y = geometric_targets(poses, labels, ego_status)
    bce = F.binary_cross_entropy_with_logits(z, y, reduction='none').sum(-1).mean()
    pair = .5 * sum(pair_loss(z[..., i], y[..., i]) for i in (1, 2))
    ade = (poses[..., :2] - labels['target'][:, None, :, :2]).norm(dim=-1).mean(-1)
    target = (-ade.square() / (2 * .5**2)).softmax(-1)
    imit = -(target * im.log_softmax(-1)).sum(-1).mean()
    unsafe = (y[..., :2] == 0).any(-1)
    suppress = (-torch.log(1. - im.softmax(-1) + 1e-6) * unsafe).mean()
    return bce + .5 * pair + imit + .1 * suppress
