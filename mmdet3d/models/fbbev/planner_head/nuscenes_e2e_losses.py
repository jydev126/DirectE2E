"""Thin nuScenes loss adapter reusing verified mmp_geometry and NavsimAuxHeads.losses."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from ..aux_heads.navsim_aux_heads import NavsimAuxHeads
from .mmp_geometry import headings, prefix_valid, safety_geometry


def _geometry(path, valid, labels, path_heading=None):
    # Uses default mmp_geometry nuScenes Renault Zoe dimensions (4.084, 1.85, 1.0565, 1.485793).
    return safety_geometry(
        path,
        valid,
        labels['future_boxes'],
        labels['future_valid'],
        labels['sdf'],
        labels['has_valid_map'],
        exempt_stopped=False,
        path_heading=path_heading,
    )


def quality_targets(path, gt_xy, valid, labels, ego_status, path_heading=None):
    valid = prefix_valid(valid)
    geo = _geometry(path, valid, labels, path_heading)
    disp = torch.diff(path, dim=2, prepend=torch.zeros_like(path[:, :, :1]))
    velocity = disp / 0.5
    yaw = headings(path)
    tangent = torch.stack((yaw.cos(), yaw.sin()), -1)
    ttc = geo['nc'].clone()
    for horizon in (0.5, 1.0):
        shifted = path + tangent * velocity.norm(dim=-1, keepdim=True) * horizon
        ttc &= _geometry(shifted, valid, labels, yaw if path_heading is None else path_heading)['nc']

    v_mask = valid[:, None, :].to(path)
    dist = (disp.norm(dim=-1) * v_mask).sum(-1)
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_dist = (gt_disp.norm(dim=-1) * valid.to(path)).sum(-1)
    ep = (dist / gt_dist[:, None].clamp_min(2.0)).clamp(0.0, 1.0)

    accel = torch.diff(velocity, dim=2, prepend=ego_status[:, None, None, :2].expand(-1, path.size(1), -1, -1)) / 0.5
    longitudinal = (accel * tangent).sum(-1)
    lateral = accel[..., 1] * tangent[..., 0] - accel[..., 0] * tangent[..., 1]
    step_comf = ((longitudinal >= -4.0) & (longitudinal <= 2.4) & (lateral.abs() <= 4.89)) | (~valid[:, None, :])
    comfort = step_comf.all(-1)

    targets = torch.stack((geo['nc'], geo['dac'], ttc, ep, comfort), -1).to(path)
    has_any = valid.any(-1)[:, None]
    mask = has_any[:, :, None].expand_as(targets).to(path).clone()
    mask[..., 1] = geo['dac_valid'].to(path)
    return targets, mask


def planning_losses(pred, labels, ego_status):
    gt = labels['target']  # [B, 6, 3]
    valid = prefix_valid(labels['fut_valid'])  # [B, 6]
    has_any = valid.any(-1)
    gt_xy = gt[..., :2]
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_heading = torch.stack((gt[..., 2].sin(), gt[..., 2].cos()), -1)
    v_f = valid.to(gt_xy)
    v_denom = v_f.sum(-1).clamp_min(1.0)

    b = gt.size(0)
    rows = torch.arange(b, device=gt.device)
    final = pred['layers'][-1]['traj']
    closest = (((final.detach() - gt_xy[:, None]).norm(dim=-1) * v_f[:, None]).sum(-1) / v_denom[:, None]).argmin(-1)

    reg = gt.new_zeros(b)
    distill = gt.new_zeros(b)
    for weight, layer in zip((0.25, 0.5, 1.0), pred['layers']):
        winner = (((layer['traj'].detach() - gt_xy[:, None]).norm(dim=-1) * v_f[:, None]).sum(-1) / v_denom[:, None]).argmin(-1)
        d_loss = ((layer['disp'][rows, winner] - gt_disp).abs().mean(-1) * v_f).sum(-1) / v_denom
        t_loss = ((layer['traj'][rows, winner] - gt_xy).abs().mean(-1) * v_f).sum(-1) / v_denom
        h_loss = (
            F.smooth_l1_loss(layer['heading'][rows, winner], gt_heading, reduction='none').mean(-1) * v_f
        ).sum(-1) / v_denom
        reg = reg + weight * (d_loss + 0.5 * t_loss + 0.5 * h_loss) * has_any.to(gt_xy)

        values = []
        for i in range(b):
            pseudo = labels['pseudo'][i, labels['pseudo_valid'][i].bool()]
            keep = torch.arange(layer['traj'].size(1), device=gt.device) != winner[i]
            candidates = layer['traj'][i, keep]
            if not len(pseudo) or not valid[i].all():
                values.append(candidates.sum() * 0.0)
                continue
            cost = (candidates[:, None] - pseudo[None]).abs().mean((2, 3))
            r, c = linear_sum_assignment(cost.detach().cpu().numpy())
            values.append(cost[r, c].sum())
        distill = distill + weight * torch.stack(values)

    cls = F.cross_entropy(pred['z_im'], closest, reduction='none') * has_any.to(gt_xy)
    vec = pred['layers'][-1]['heading']
    path_heading = torch.atan2(vec[..., 0], vec[..., 1])
    geo = _geometry(final, valid, labels, path_heading)
    with torch.no_grad():
        targets, mask = quality_targets(final.detach(), gt_xy, valid, labels, ego_status, path_heading.detach())
    sub = F.binary_cross_entropy_with_logits(pred['z_safe'], targets, reduction='none')
    sub[..., 3] = F.smooth_l1_loss(pred['z_safe'][..., 3].sigmoid(), targets[..., 3], reduction='none')
    sub = (sub * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1.0)

    per_sample = 5.0 * reg + cls + 1.5 * distill + 2.0 * geo['coll'] + geo['road'] + 1.5 * sub
    return dict(
        plan=(per_sample * labels['sample_weight']).mean(),
        im_reg=reg.mean(),
        im_cls=cls.mean(),
        distill=distill.mean(),
        coll=geo['coll'].mean(),
        road=geo['road'].mean(),
        subscore=sub.mean(),
    )


def total_losses(output, labels, features, cfg):
    parts = {
        **planning_losses(output, labels, features['ego_status']),
        **NavsimAuxHeads.losses(output['aux'], labels),
    }
    parts['total'] = parts['plan'] + float(cfg['w_det']) * parts['det'] + float(cfg['w_seg']) * parts['seg']
    return parts
