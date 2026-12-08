"""Shared offline/online geometry; x forward, y left, tensors [..., Y, X]."""
import torch
import torch.nn.functional as F

LENGTH, WIDTH, RADIUS, CENTER_OFFSET = 4.084, 1.85, 1.0565, 1.485793


def prefix_valid(mask):
    return mask.bool().long().cumprod(-1).bool()


def headings(path):
    # Phase 0 smoothstep heading, including finite gradients at standstill.
    delta = torch.diff(path, dim=-2, prepend=torch.zeros_like(path[..., :1, :]))
    prev = torch.zeros_like(path[..., 0, 0])
    result = []
    for t in range(path.shape[-2]):
        moving = delta[..., t, :].square().sum(-1) > 1e-8
        dx = torch.where(moving, delta[..., t, 0], torch.ones_like(prev))
        dy = torch.where(moving, delta[..., t, 1], torch.zeros_like(prev))
        angle = torch.atan2(dy, dx)
        u = (delta[..., t, :].square().sum(-1)/.25**2).clamp(0, 1)
        difference = torch.atan2((angle-prev).sin(), (angle-prev).cos())
        prev = prev + u.square()*(3-2*u)*difference
        result.append(prev)
    return torch.stack(result, -1)


def body_circles(path, geometry=None, path_heading=None):
    length, width, radius, center_offset = geometry or (LENGTH, WIDTH, RADIUS, CENTER_OFFSET)
    yaw = headings(path) if path_heading is None else path_heading
    direction = torch.stack((yaw.cos(), yaw.sin()), -1)
    offsets = path.new_tensor([-.375, -.125, .125, .375])*length + center_offset
    return path[..., None, :] + direction[..., None, :]*offsets[:, None], yaw


def bev_grid(points):
    # align_corners=False: first cell centre is (-15.75, -31.75).
    return (points-points.new_tensor([-16., -32.]))/64.*2-1


def sample_bev(bev, points):
    b = bev.shape[0]
    sampled = F.grid_sample(bev, bev_grid(points).reshape(b, -1, 1, 2),
                            mode='bilinear', padding_mode='zeros', align_corners=False)
    return sampled[:, :, :, 0].transpose(1, 2).reshape(*points.shape[:-1], bev.shape[1])


def safety_geometry(path, valid, boxes, box_valid, sdf, has_map, exempt_stopped: bool = False, geometry=None, path_heading=None):
    """Per-sample losses and mode targets, with no gradient from masked steps.

    path [B,K,6,2], OBB [B,A,6,5], SDF [B,288,288]. Rear-impact
    exemption uses the nearest contact on the actor OBB and closing motion.
    """
    length, width, radius, center_offset = geometry or (LENGTH, WIDTH, RADIUS, CENTER_OFFSET)
    valid = prefix_valid(valid)
    path = torch.where(valid[:, None, :, None], path, torch.zeros_like(path))
    centers, yaw = body_circles(path, geometry, path_heading)
    good = box_valid.bool() & torch.isfinite(boxes).all(-1) & (boxes[..., 2:4] > 0).all(-1)
    boxes = torch.where(good[..., None], boxes, torch.zeros_like(boxes))
    rel = centers[:, :, None]-boxes[:, None, :, :, None, :2]
    byaw = boxes[:, None, :, :, None, 4]
    x = rel[..., 0]*byaw.cos()+rel[..., 1]*byaw.sin()
    y = -rel[..., 0]*byaw.sin()+rel[..., 1]*byaw.cos()
    local = torch.stack((x, y), -1)
    half = boxes[:, None, :, :, None, 2:4]/2
    q = local.abs()-half
    clearance = torch.linalg.vector_norm(q.clamp_min(0), dim=-1)+q.max(-1).values.clamp_max(0)-radius
    # Nearest actor surface point expressed in ego heading coordinates.
    closest = local.clamp(-half, half)
    contact = torch.stack((closest[..., 0]*byaw.cos()-closest[..., 1]*byaw.sin(),
                           closest[..., 0]*byaw.sin()+closest[..., 1]*byaw.cos()), -1)
    contact = contact+boxes[:, None, :, :, None, :2]
    body_center = path+torch.stack((yaw.cos(), yaw.sin()), -1)*center_offset
    to_contact = contact-body_center[:, :, None, :, None]
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)[:, :, None, :, None]
    behind_contact = (to_contact*forward).sum(-1) < -.5*to_contact.norm(dim=-1)
    actor_rel = boxes[:, None, :, :, :2]-body_center[:, :, None]
    actor_long = (actor_rel*forward[..., 0, :]).sum(-1)
    # Positive change in relative longitudinal location means approaching from behind.
    closing = torch.diff(actor_long, dim=-1, prepend=actor_long[..., :1]) > 0
    closing[..., 0] = closing[..., 1] & good[:, None, :, 1]
    rear = behind_contact & (actor_long < -length/2)[..., None] & closing[..., None]
    delta = torch.diff(path, dim=-2, prepend=torch.zeros_like(path[..., :1, :]))
    stopped = delta.norm(dim=-1)/.5 < .5
    responsible = ~rear
    if exempt_stopped:
        responsible = responsible & ~stopped[:, :, None, :, None]
    cmask = valid[:, None, None, :, None] & good[:, None, :, :, None] & responsible.detach()
    penalty = F.relu(.2-clearance).square()
    coll_mode = torch.where(cmask, penalty, 0).sum((2, 3, 4))/cmask.sum((2, 3, 4)).clamp_min(1)
    nc = ~((clearance < .1) & cmask).any((2, 3, 4))

    b, k, t, c, _ = centers.shape
    norm = (centers-centers.new_tensor([-20., -36.]))/72.*2-1
    values = F.grid_sample(sdf[:, None].to(path), norm.reshape(b, -1, 1, 2),
                           mode='bilinear', align_corners=False, padding_mode='border').reshape(b, k, t, c)
    rmask = valid[:, None, :, None] & has_map[:, None, None, None].bool()
    rmask = rmask & (centers.square().sum(-1) <= (50.-radius)**2)
    rectangle = ((centers[..., 0] >= -19.875) & (centers[..., 0] <= 51.875)
                 & (centers[..., 1] >= -35.875) & (centers[..., 1] <= 35.875))
    rmask = rmask & rectangle
    road_mode = torch.where(rmask, F.relu(radius+.2-values).square(), 0).sum((2, 3))/rmask.sum((2, 3)).clamp_min(1)
    violation = ((values < radius) & rmask).any((2, 3))
    complete = (~valid[:, None, :, None] | rmask).all((2, 3))
    dac = ~violation & complete
    dac_valid = has_map[:, None].bool() & valid.any(-1)[:, None] & (violation | complete)
    return dict(coll=coll_mode.mean(-1), road=road_mode.mean(-1), nc=nc, dac=dac,
                nc_valid=valid.any(-1)[:, None].expand(-1, k), dac_valid=dac_valid,
                valid_road=rmask, road_complete=complete,
                min_clearance=torch.where(cmask, clearance, torch.inf).amin((2, 3, 4)),
                min_sdf=torch.where(rmask, values, torch.inf).amin((2, 3)))
