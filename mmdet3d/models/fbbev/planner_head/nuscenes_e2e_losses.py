"""DirectE2E nuScenes planning-only losses (zero detection or segmentation losses)."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from .mmp_geometry import headings, lane_direction_compliance, prefix_valid, safety_geometry


def _geometry(path, valid, labels, path_heading=None, need_road=True):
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
        need_road=need_road,
    )


def quality_targets(path, gt_xy, valid, labels, ego_status, path_heading=None, include_ddc=False, geo=None, ddc_out=None):
    valid = prefix_valid(valid)
    if geo is None:
        geo = _geometry(path, valid, labels, path_heading)
    disp = torch.diff(path, dim=2, prepend=torch.zeros_like(path[:, :, :1]))
    velocity = disp / 0.5
    yaw = headings(path)
    tangent = torch.stack((yaw.cos(), yaw.sin()), -1)
    ttc = geo['nc'].clone()
    for horizon in (0.5, 1.0):
        shifted = path + tangent * velocity.norm(dim=-1, keepdim=True) * horizon
        ttc &= _geometry(shifted, valid, labels, yaw if path_heading is None else path_heading, need_road=False)['nc']

    v_mask = valid[:, None, :].to(path)
    dist = (disp.norm(dim=-1) * v_mask).sum(-1)
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_dist = (gt_disp.norm(dim=-1) * valid.to(path)).sum(-1)
    # Match official stopped progress neutrality: never reward creeping when expert is stopped (gt_dist < 2m).
    ep = torch.where(
        gt_dist[:, None] < 2.0,
        torch.ones_like(dist),
        (dist / gt_dist[:, None].clamp_min(2.0)).clamp(0.0, 1.0),
    )

    accel = torch.diff(velocity, dim=2, prepend=ego_status[:, None, None, :2].expand(-1, path.size(1), -1, -1)) / 0.5
    longitudinal = (accel * tangent).sum(-1)
    lateral = accel[..., 1] * tangent[..., 0] - accel[..., 0] * tangent[..., 1]
    step_comf = ((longitudinal >= -4.0) & (longitudinal <= 2.4) & (lateral.abs() <= 4.89)) | (~valid[:, None, :])
    comfort = step_comf.all(-1)

    has_any = valid.any(-1)[:, None]
    cols = [geo['nc'], geo['dac'], ttc, ep, comfort]
    if include_ddc:
        if ddc_out is None:
            ddc_out = lane_direction_compliance(path, valid, labels['lane_dir'], labels['has_valid_map'])
        cols.append(ddc_out['ddc'])
    targets = torch.stack(cols, -1).to(path)
    mask = has_any[:, :, None].expand_as(targets).to(path).clone()
    mask[..., 1] = geo['dac_valid'].to(path)
    if include_ddc:
        mask[..., 5] = ddc_out['ddc_valid'].to(path)
    return targets, mask


def _batched_distill(layers, winners, pseudo, pseudo_valid, all_valid):
    """Compute 3-layer Hungarian distillation with a single batched device->CPU transfer."""
    b = winners.shape[1]
    all_costs = torch.stack([(layer['traj'][:, :, None] - pseudo[:, None]).abs().mean((3, 4)) for layer in layers], 0)
    costs_np = all_costs.detach().cpu().numpy()
    winners_np = winners.detach().cpu().numpy()
    pvalid_np = pseudo_valid.bool().detach().cpu().numpy()
    full_np = all_valid.bool().detach().cpu().numpy()
    distill = pseudo.new_zeros(b)
    for l_idx, weight in enumerate((0.25, 0.5, 1.0)):
        vals = []
        for i in range(b):
            valid_cols = pvalid_np[i].nonzero()[0]
            if not len(valid_cols) or not full_np[i]:
                vals.append(all_costs[l_idx, i].sum() * 0.0)
                continue
            w = int(winners_np[l_idx, i])
            sub = costs_np[l_idx, i][:, valid_cols].copy()
            sub[w, :] = 1e9
            r, c = linear_sum_assignment(sub)
            vals.append(all_costs[l_idx, i, r, valid_cols[c]].sum())
        distill = distill + weight * torch.stack(vals)
    return distill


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
    winners = []
    for weight, layer in zip((0.25, 0.5, 1.0), pred['layers']):
        winner = (((layer['traj'].detach() - gt_xy[:, None]).norm(dim=-1) * v_f[:, None]).sum(-1) / v_denom[:, None]).argmin(-1)
        winners.append(winner)
        d_loss = ((layer['disp'][rows, winner] - gt_disp).abs().mean(-1) * v_f).sum(-1) / v_denom
        t_loss = ((layer['traj'][rows, winner] - gt_xy).abs().mean(-1) * v_f).sum(-1) / v_denom
        h_loss = (
            F.smooth_l1_loss(layer['heading'][rows, winner], gt_heading, reduction='none').mean(-1) * v_f
        ).sum(-1) / v_denom
        reg = reg + weight * (d_loss + 0.5 * t_loss + 0.5 * h_loss) * has_any.to(gt_xy)

    distill = _batched_distill(pred['layers'], torch.stack(winners, 0), labels['pseudo'], labels['pseudo_valid'], valid.all(-1))
    cls = F.cross_entropy(pred['z_im'], closest, reduction='none') * has_any.to(gt_xy)
    vec = pred['layers'][-1]['heading']
    path_heading = torch.atan2(vec[..., 0], vec[..., 1])
    geo = _geometry(final, valid, labels, path_heading)
    include_ddc = pred['z_safe'].shape[-1] >= 6
    if include_ddc and 'lane_dir' not in labels:
        raise KeyError('6-dim z_safe requires lane_dir in nuScenes cache')
    ddc_out = None
    ddc_loss = gt.new_zeros(b)
    if include_ddc:
        ddc_out = lane_direction_compliance(final, valid, labels['lane_dir'], labels['has_valid_map'])
        ddc_loss = ddc_out['ddc_loss']
    with torch.no_grad():
        targets, mask = quality_targets(
            final.detach(), gt_xy, valid, labels, ego_status, path_heading.detach(),
            include_ddc=include_ddc, geo=geo, ddc_out=ddc_out,
        )
    # Mild label smoothing (0.02) on binary quality dims prevents DAC/safety logit overconfidence;
    # proper BCEWithLogits on continuous EP avoids sigmoid-derivative vanishing.
    smooth = targets.clone()
    for d in range(smooth.shape[-1]):
        if d != 3:
            smooth[..., d] = smooth[..., d] * 0.96 + 0.02
    sub = F.binary_cross_entropy_with_logits(pred['z_safe'], smooth, reduction='none')
    sub = (sub * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1.0)

    per_sample = 5.0 * reg + cls + 1.5 * distill + 2.0 * geo['coll'] + geo['road'] + 0.5 * ddc_loss + 1.5 * sub
    total = (per_sample * labels['sample_weight']).mean()
    return dict(
        total=total,
        plan=total,
        im_reg=reg.mean(),
        im_cls=cls.mean(),
        distill=distill.mean(),
        coll=geo['coll'].mean(),
        road=geo['road'].mean(),
        ddc=ddc_loss.mean(),
        subscore=sub.mean(),
    )


def gtrs_planning_losses(pred, labels, ego_status, imi_sigma=0.5):
    """Generator losses unchanged; GTRS-style decoupled scorer losses on detached mixed candidates.

    - Generator: winner-takes-all reg + Hungarian pseudo distill + differentiable coll/road/ddc (as before).
    - Scorer sub: same smoothed 6-dim BCE, over 64 detached proposals + static/perturbed negatives.
    - Scorer imitation: GTRS soft target softmax(-sum_t ||xy - gt||^2 / sigma) with soft cross-entropy.
    """
    gt = labels['target']
    valid = prefix_valid(labels['fut_valid'])
    has_any = valid.any(-1)
    gt_xy = gt[..., :2]
    gt_disp = torch.diff(gt_xy, dim=1, prepend=torch.zeros_like(gt_xy[:, :1]))
    gt_heading = torch.stack((gt[..., 2].sin(), gt[..., 2].cos()), -1)
    v_f = valid.to(gt_xy)
    v_denom = v_f.sum(-1).clamp_min(1.0)
    b = gt.size(0)
    rows = torch.arange(b, device=gt.device)
    final = pred['layers'][-1]['traj']

    reg = gt.new_zeros(b)
    winners = []
    for weight, layer in zip((0.25, 0.5, 1.0), pred['layers']):
        winner = (((layer['traj'].detach() - gt_xy[:, None]).norm(dim=-1) * v_f[:, None]).sum(-1) / v_denom[:, None]).argmin(-1)
        winners.append(winner)
        d_loss = ((layer['disp'][rows, winner] - gt_disp).abs().mean(-1) * v_f).sum(-1) / v_denom
        t_loss = ((layer['traj'][rows, winner] - gt_xy).abs().mean(-1) * v_f).sum(-1) / v_denom
        h_loss = (
            F.smooth_l1_loss(layer['heading'][rows, winner], gt_heading, reduction='none').mean(-1) * v_f
        ).sum(-1) / v_denom
        reg = reg + weight * (d_loss + 0.5 * t_loss + 0.5 * h_loss) * has_any.to(gt_xy)
    distill = _batched_distill(pred['layers'], torch.stack(winners, 0), labels['pseudo'], labels['pseudo_valid'], valid.all(-1))

    vec = pred['layers'][-1]['heading']
    path_heading = torch.atan2(vec[..., 0], vec[..., 1])
    geo = _geometry(final, valid, labels, path_heading)
    include_ddc = pred['cand_z_safe'].shape[-1] >= 6
    if include_ddc and 'lane_dir' not in labels:
        raise KeyError('6-dim z_safe requires lane_dir in nuScenes cache')
    ddc_out = None
    ddc_loss = gt.new_zeros(b)
    if include_ddc:
        ddc_out = lane_direction_compliance(final, valid, labels['lane_dir'], labels['has_valid_map'])
        ddc_loss = ddc_out['ddc_loss']

    k = int(pred['num_gen'])
    cand = pred['cand_traj']
    cand_yaw = pred['cand_yaw']
    with torch.no_grad():
        t_gen, m_gen = quality_targets(
            final.detach(), gt_xy, valid, labels, ego_status, path_heading.detach(),
            include_ddc=include_ddc, geo=geo, ddc_out=ddc_out,
        )
        if cand.size(1) > k:
            aug_ddc = None
            if include_ddc:
                aug_ddc = lane_direction_compliance(cand[:, k:], valid, labels['lane_dir'], labels['has_valid_map'], path_heading=cand_yaw[:, k:])
            t_aug, m_aug = quality_targets(
                cand[:, k:], gt_xy, valid, labels, ego_status, cand_yaw[:, k:],
                include_ddc=include_ddc, ddc_out=aug_ddc,
            )
            targets = torch.cat((t_gen, t_aug), 1)
            mask = torch.cat((m_gen, m_aug), 1)
        else:
            targets, mask = t_gen, m_gen
        smooth = targets.clone()
        for d in range(smooth.shape[-1]):
            if d != 3:
                smooth[..., d] = smooth[..., d] * 0.96 + 0.02
        # Negative = any binary hard constraint violated (NC, DAC, TTC, Comfort, DDC) where supervised.
        binary = [d for d in range(targets.shape[-1]) if d != 3]
        viol = ((targets[..., binary] < 0.5) & (mask[..., binary] > 0)).any(-1).to(gt_xy)

        d2 = ((cand - gt_xy[:, None]).square().sum(-1) * v_f[:, None]).sum(-1)
        imi_target = (-d2 / float(imi_sigma)).softmax(-1)

    bce = F.binary_cross_entropy_with_logits(pred['cand_z_safe'], smooth, reduction='none') * mask
    sub = bce.sum((1, 2)) / mask.sum((1, 2)).clamp_min(1.0)
    sub_gen = bce[:, :k].sum((1, 2)) / mask[:, :k].sum((1, 2)).clamp_min(1.0)
    sub_aug = bce[:, k:].sum((1, 2)) / mask[:, k:].sum((1, 2)).clamp_min(1.0)
    cls = -(imi_target * pred['cand_z_im'].log_softmax(-1)).sum(-1) * has_any.to(gt_xy)

    per_sample = 5.0 * reg + cls + 1.5 * distill + 2.0 * geo['coll'] + geo['road'] + 0.5 * ddc_loss + 1.5 * sub
    total = (per_sample * labels['sample_weight']).mean()
    return dict(
        total=total,
        plan=total,
        im_reg=reg.mean(),
        im_cls=cls.mean(),
        distill=distill.mean(),
        coll=geo['coll'].mean(),
        road=geo['road'].mean(),
        ddc=ddc_loss.mean(),
        subscore=sub.mean(),
        sub_gen=sub_gen.mean(),
        sub_aug=sub_aug.mean(),
        neg_gen=viol[:, :k].mean(),
        neg_aug=viol[:, k:].mean() if cand.size(1) > k else viol.new_zeros(()),
    )
