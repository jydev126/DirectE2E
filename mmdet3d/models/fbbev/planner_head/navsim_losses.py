"""NAVSIM geometry and per-example planning losses, independent of perception."""
import math
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .mmp_geometry import safety_geometry, headings

# Official nuPlan Pacifica: front=4.049, rear=1.127, width=2*1.1485.
# Four equal longitudinal strips, each covered by its circumscribed circle.
LENGTH, WIDTH, CENTER_OFFSET = 5.176, 2.297, 1.461
RADIUS = math.hypot(LENGTH/8, WIDTH/2)
GEOMETRY = (LENGTH, WIDTH, RADIUS, CENTER_OFFSET)


def geometry(path, labels, path_heading=None):
    return safety_geometry(path, torch.ones(path.size(0), 8, device=path.device, dtype=torch.bool),
                           labels['future_boxes'], labels['future_valid'], labels['sdf'],
                           labels['has_valid_map'], exempt_stopped=False, geometry=GEOMETRY, path_heading=path_heading)


def quality_targets(path, gt, labels, ego_status, path_heading=None):
    geo = geometry(path, labels, path_heading)
    disp = torch.diff(path, dim=2, prepend=torch.zeros_like(path[:, :, :1]))
    velocity = disp/.5
    yaw = headings(path)
    tangent = torch.stack((yaw.cos(), yaw.sin()), -1)
    ttc = geo['nc'].clone()
    for horizon in (.5, 1.):
        shifted = path+tangent*velocity.norm(dim=-1, keepdim=True)*horizon
        # Obstacles remain at the corresponding future timestamp, per TTC projection.
        ttc &= geometry(shifted, labels, yaw if path_heading is None else path_heading)['nc']
    dist = disp.norm(dim=-1).sum(-1)
    gt_dist = torch.diff(gt[..., :2], dim=1, prepend=torch.zeros_like(gt[:, :1, :2])).norm(dim=-1).sum(-1)
    ep = (dist/gt_dist[:, None].clamp_min(2.)).clamp(0, 1)
    acceleration = torch.diff(velocity, dim=2, prepend=ego_status[:, None, None, :2].expand(-1, path.size(1), -1, -1))/.5
    longitudinal = (acceleration*tangent).sum(-1)
    lateral = acceleration[..., 1]*tangent[..., 0]-acceleration[..., 0]*tangent[..., 1]
    comfort = ((longitudinal >= -4) & (longitudinal <= 2.4) & (lateral.abs() <= 4.89)).all(-1)
    targets = torch.stack((geo['nc'], geo['dac'], ttc, ep, comfort), -1).to(path)
    mask = torch.ones_like(targets); mask[..., 1] = geo['dac_valid']
    return targets, mask


def planning_losses(pred, gt, labels, ego_status):
    gt_xy = gt[..., :2]
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_heading = torch.stack((gt[..., 2].sin(), gt[..., 2].cos()), -1)
    b = gt.size(0); rows = torch.arange(b, device=gt.device)
    final = pred['layers'][-1]['traj']
    closest = (final.detach()-gt_xy[:, None]).norm(dim=-1).mean(-1).argmin(-1)
    reg, distill = gt.new_zeros(b), gt.new_zeros(b)
    for weight, layer in zip((.25, .5, 1.), pred['layers']):
        winner = (layer['traj'].detach()-gt_xy[:, None]).norm(dim=-1).mean(-1).argmin(-1)
        reg = reg+weight*((layer['disp'][rows, winner]-gt_disp).abs().mean((1, 2))
                         +.5*(layer['traj'][rows, winner]-gt_xy).abs().mean((1, 2))
                         +.5*F.smooth_l1_loss(layer['heading'][rows, winner], gt_heading, reduction='none').mean((1, 2)))
        values = []
        for i in range(b):
            pseudo = labels['pseudo'][i, labels['pseudo_valid'][i].bool()]
            keep = torch.arange(64, device=gt.device) != winner[i]
            candidates = layer['traj'][i, keep]
            if not len(pseudo):
                values.append(candidates.sum()*0)
                continue
            cost = (candidates[:, None]-pseudo[None]).abs().mean((2, 3))
            r, c = linear_sum_assignment(cost.detach().cpu().numpy())
            values.append(cost[r, c].sum())
        distill = distill+weight*torch.stack(values)
    cls = F.cross_entropy(pred['z_im'], closest, reduction='none')
    vector = pred['layers'][-1]['heading']
    path_heading = torch.atan2(vector[..., 0], vector[..., 1])
    geo = geometry(final, labels, path_heading)
    with torch.no_grad():
        targets, mask = quality_targets(final.detach(), gt, labels, ego_status, path_heading.detach())
    sub = F.binary_cross_entropy_with_logits(pred['z_safe'], targets, reduction='none')
    sub[..., 3] = F.smooth_l1_loss(pred['z_safe'][..., 3].sigmoid(), targets[..., 3], reduction='none')
    sub = (sub*mask).sum((1, 2))/mask.sum((1, 2)).clamp_min(1)
    per_sample = 5*reg+cls+1.5*distill+2*geo['coll']+geo['road']+1.5*sub
    return dict(plan=(per_sample*labels['sample_weight']).mean(), im_reg=reg.mean(), im_cls=cls.mean(),
                distill=distill.mean(), coll=geo['coll'].mean(), road=geo['road'].mean(), subscore=sub.mean())
