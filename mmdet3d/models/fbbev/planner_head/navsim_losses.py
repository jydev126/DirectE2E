"""NAVSIM geometry and per-example planning losses, independent of perception."""
import math
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .mmp_geometry import safety_geometry, headings, lane_direction_compliance

# Official nuPlan Pacifica: front=4.049, rear=1.127, width=2*1.1485.
# Four equal longitudinal strips, each covered by its circumscribed circle.
LENGTH, WIDTH, CENTER_OFFSET = 5.176, 2.297, 1.461
RADIUS = math.hypot(LENGTH/8, WIDTH/2)
GEOMETRY = (LENGTH, WIDTH, RADIUS, CENTER_OFFSET)


def geometry(path, labels, path_heading=None, need_road=True):
    return safety_geometry(path, torch.ones(path.size(0), 8, device=path.device, dtype=torch.bool),
                           labels['future_boxes'], labels['future_valid'], labels['sdf'],
                           labels['has_valid_map'], exempt_stopped=False, geometry=GEOMETRY,
                           path_heading=path_heading, need_road=need_road)


def quality_targets(path, gt, labels, ego_status, path_heading=None, include_ddc=False, geo=None, ddc_out=None):
    if geo is None:
        geo = geometry(path, labels, path_heading)
    disp = torch.diff(path, dim=2, prepend=torch.zeros_like(path[:, :, :1]))
    velocity = disp/.5
    yaw = headings(path)
    tangent = torch.stack((yaw.cos(), yaw.sin()), -1)
    ttc = geo['nc'].clone()
    for horizon in (.5, 1.):
        shifted = path+tangent*velocity.norm(dim=-1, keepdim=True)*horizon
        # Obstacles remain at the corresponding future timestamp, per TTC projection; road SDF not needed here.
        ttc &= geometry(shifted, labels, yaw if path_heading is None else path_heading, need_road=False)['nc']
    dist = disp.norm(dim=-1).sum(-1)
    gt_dist = torch.diff(gt[..., :2], dim=1, prepend=torch.zeros_like(gt[:, :1, :2])).norm(dim=-1).sum(-1)
    # Match official <5m/stopped progress neutrality: never reward creeping when expert is stopped (gt_dist < 2m).
    ep = torch.where(gt_dist[:, None] < 2., torch.ones_like(dist), (dist/gt_dist[:, None].clamp_min(2.)).clamp(0, 1))
    acceleration = torch.diff(velocity, dim=2, prepend=ego_status[:, None, None, :2].expand(-1, path.size(1), -1, -1))/.5
    longitudinal = (acceleration*tangent).sum(-1)
    lateral = acceleration[..., 1]*tangent[..., 0]-acceleration[..., 0]*tangent[..., 1]
    comfort = ((longitudinal >= -4) & (longitudinal <= 2.4) & (lateral.abs() <= 4.89)).all(-1)
    cols = [geo['nc'], geo['dac'], ttc, ep, comfort]
    if include_ddc:
        if ddc_out is None:
            valid = torch.ones(path.size(0), path.size(2), device=path.device, dtype=torch.bool)
            ddc_out = lane_direction_compliance(path, valid, labels['lane_dir'], labels['has_valid_map'])
        cols.append(ddc_out['ddc'])
    targets = torch.stack(cols, -1).to(path)
    mask = torch.ones_like(targets); mask[..., 1] = geo['dac_valid']
    if include_ddc:
        mask[..., 5] = ddc_out['ddc_valid'].to(path)
    return targets, mask


def _batched_distill(layers, winners, pseudo, pseudo_valid):
    """Compute 3-layer Hungarian distillation with a single batched device->CPU transfer."""
    b, k = layers[0]['traj'].shape[:2]
    all_costs = torch.stack([(layer['traj'][:, :, None] - pseudo[:, None]).abs().mean((3, 4)) for layer in layers], 0)
    costs_np = all_costs.detach().cpu().numpy()
    winners_np = winners.detach().cpu().numpy()
    pvalid_np = pseudo_valid.bool().detach().cpu().numpy()
    distill = pseudo.new_zeros(b)
    for l_idx, weight in enumerate((.25, .5, 1.)):
        vals = []
        for i in range(b):
            valid_cols = pvalid_np[i].nonzero()[0]
            if not len(valid_cols):
                vals.append(all_costs[l_idx, i].sum() * 0.)
                continue
            w = int(winners_np[l_idx, i])
            sub = costs_np[l_idx, i][:, valid_cols].copy()
            sub[w, :] = 1e9
            r, c = linear_sum_assignment(sub)
            vals.append(all_costs[l_idx, i, r, valid_cols[c]].sum())
        distill = distill + weight * torch.stack(vals)
    return distill


def planning_losses(pred, gt, labels, ego_status):
    gt_xy = gt[..., :2]
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_heading = torch.stack((gt[..., 2].sin(), gt[..., 2].cos()), -1)
    b = gt.size(0); rows = torch.arange(b, device=gt.device)
    final = pred['layers'][-1]['traj']
    closest = (final.detach()-gt_xy[:, None]).norm(dim=-1).mean(-1).argmin(-1)
    reg = gt.new_zeros(b)
    winners = []
    for weight, layer in zip((.25, .5, 1.), pred['layers']):
        winner = (layer['traj'].detach()-gt_xy[:, None]).norm(dim=-1).mean(-1).argmin(-1)
        winners.append(winner)
        reg = reg+weight*((layer['disp'][rows, winner]-gt_disp).abs().mean((1, 2))
                         +.5*(layer['traj'][rows, winner]-gt_xy).abs().mean((1, 2))
                         +.5*F.smooth_l1_loss(layer['heading'][rows, winner], gt_heading, reduction='none').mean((1, 2)))
    distill = _batched_distill(pred['layers'], torch.stack(winners, 0), labels['pseudo'], labels['pseudo_valid'])
    cls = F.cross_entropy(pred['z_im'], closest, reduction='none')
    vector = pred['layers'][-1]['heading']
    path_heading = torch.atan2(vector[..., 0], vector[..., 1])
    geo = geometry(final, labels, path_heading)
    include_ddc = pred['z_safe'].shape[-1] >= 6
    if include_ddc and 'lane_dir' not in labels:
        raise KeyError('6-dim z_safe requires lane_dir in NAVSIM cache')
    ddc_out = None
    ddc_loss = gt.new_zeros(b)
    if include_ddc:
        valid = torch.ones(b, final.size(2), device=gt.device, dtype=torch.bool)
        ddc_out = lane_direction_compliance(final, valid, labels['lane_dir'], labels['has_valid_map'])
        ddc_loss = ddc_out['ddc_loss']
    with torch.no_grad():
        targets, mask = quality_targets(final.detach(), gt, labels, ego_status, path_heading.detach(),
                                        include_ddc=include_ddc, geo=geo, ddc_out=ddc_out)
    # Mild label smoothing (0.02) on binary quality dims prevents DAC/safety logit overconfidence;
    # proper BCEWithLogits on continuous EP avoids sigmoid-derivative vanishing.
    smooth = targets.clone()
    for d in range(smooth.shape[-1]):
        if d != 3:
            smooth[..., d] = smooth[..., d] * 0.96 + 0.02
    sub = F.binary_cross_entropy_with_logits(pred['z_safe'], smooth, reduction='none')
    sub = (sub*mask).sum((1, 2))/mask.sum((1, 2)).clamp_min(1)
    per_sample = 5*reg+cls+1.5*distill+2*geo['coll']+geo['road']+0.5*ddc_loss+1.5*sub
    return dict(plan=(per_sample*labels['sample_weight']).mean(), im_reg=reg.mean(), im_cls=cls.mean(),
                distill=distill.mean(), coll=geo['coll'].mean(), road=geo['road'].mean(),
                ddc=ddc_loss.mean(), subscore=sub.mean())
