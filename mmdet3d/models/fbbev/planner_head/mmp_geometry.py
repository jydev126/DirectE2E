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


def safety_geometry(path, valid, boxes, box_valid, sdf, has_map, exempt_stopped: bool = False, geometry=None, path_heading=None, need_road: bool = True):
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
    nc_valid = valid.any(-1)[:, None].expand(-1, path.shape[1])
    if not need_road:
        return dict(coll=coll_mode.mean(-1), nc=nc, nc_valid=nc_valid,
                    min_clearance=torch.where(cmask, clearance, torch.inf).amin((2, 3, 4)))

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
                nc_valid=nc_valid, dac_valid=dac_valid,
                valid_road=rmask, road_complete=complete,
                min_clearance=torch.where(cmask, clearance, torch.inf).amin((2, 3, 4)),
                min_sdf=torch.where(rmask, values, torch.inf).amin((2, 3)))


def rasterize_lane_dir(polylines, shape=(128, 128), lower=(-16.0, -32.0), resolution=0.5, lane_width=3.5, min_cos=0.7071):
    """Rasterize ego-frame non-intersection LANE centerlines into an int8 [2, H, W] unit tangent grid.

    Uses density-invariant conflict detection: pixels covered by lanes whose tangents disagree
    by >45 deg (dot < 0.7071, e.g. two-way dividers or overlapping forks) are masked to (0, 0).
    """
    import cv2
    import numpy as np

    h, w = shape
    dir_x = np.zeros((h, w), dtype=np.float32)
    dir_y = np.zeros((h, w), dtype=np.float32)
    state = np.zeros((h, w), dtype=np.int8)  # 0=empty, 1=valid, -1=conflict
    thickness = max(1, int(round(lane_width / resolution)))
    pad = thickness // 2 + 1
    lx, ly = float(lower[0]), float(lower[1])
    inv_res = 1.0 / float(resolution)

    for poly in polylines:
        pts = np.asarray(poly, dtype=np.float64)
        if len(pts) < 2:
            continue
        diffs = pts[1:] - pts[:-1]
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        px = np.rint((pts[:, 0] - lx) * inv_res - 0.5).astype(np.int32)
        py = np.rint((pts[:, 1] - ly) * inv_res - 0.5).astype(np.int32)
        for i in range(len(diffs)):
            seg_len = lens[i]
            if seg_len < 1e-4:
                continue
            x0, y0 = int(px[i]), int(py[i])
            x1, y1 = int(px[i + 1]), int(py[i + 1])
            bx0 = max(0, min(x0, x1) - pad)
            bx1 = min(w, max(x0, x1) + pad + 1)
            by0 = max(0, min(y0, y1) - pad)
            by1 = min(h, max(y0, y1) + pad + 1)
            if bx0 >= bx1 or by0 >= by1:
                continue
            ux = float(diffs[i, 0] / seg_len)
            uy = float(diffs[i, 1] / seg_len)
            local = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
            cv2.line(local, (x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0), 1, thickness=thickness)
            m = local.astype(bool)
            st = state[by0:by1, bx0:bx1]
            dx = dir_x[by0:by1, bx0:bx1]
            dy = dir_y[by0:by1, bx0:bx1]
            empty = m & (st == 0)
            exist = m & (st == 1)
            if exist.any():
                conflict = exist & ((dx * ux + dy * uy) < min_cos)
                if conflict.any():
                    st[conflict] = -1
            if empty.any():
                dx[empty] = ux
                dy[empty] = uy
                st[empty] = 1

    lane_dir = np.zeros((2, h, w), dtype=np.int8)
    valid = state == 1
    if valid.any():
        lane_dir[0, valid] = np.rint(dir_x[valid] * 127.0).clip(-127, 127).astype(np.int8)
        lane_dir[1, valid] = np.rint(dir_y[valid] * 127.0).clip(-127, 127).astype(np.int8)
    return lane_dir


def lane_direction_compliance(path, valid, lane_dir, has_map, path_heading=None):
    """Online driving-direction compliance (DDC) against ego-frame BEV lane tangent field.

    path: [B, K, T, 2], valid: [B, T], lane_dir: [B, 2, 128, 128] int8/float encoding
    unit lane direction (cos, sin) * 127 on x in [-16, 48), y in [-32, 32); (0, 0) = off-lane/intersection.
    Uses smoothstep trajectory motion heading by default so ddc_loss backpropagates into path displacements.
    """
    valid = prefix_valid(valid)
    yaw = headings(path) if path_heading is None else path_heading
    b, k, t = path.shape[:3]
    grid = bev_grid(path.detach()).reshape(b, k * t, 1, 2)
    # Nearest lookup avoids averaging opposite-direction lanes; grid is detached since nearest has zero spatial grad.
    sampled = F.grid_sample(lane_dir.to(path) / 127.0, grid, mode='nearest',
                            padding_mode='zeros', align_corners=False)
    vec = sampled[:, :, :, 0].transpose(1, 2).reshape(b, k, t, 2)
    norm = vec.norm(dim=-1)
    lane_valid = (norm > 0.5) & has_map[:, None, None].bool()
    unit = vec / norm.clamp_min(1e-6)[..., None]

    delta = torch.diff(path.detach(), dim=-2, prepend=torch.zeros_like(path[..., :1, :]))
    moving = delta.norm(dim=-1) > 0.25
    active = valid[:, None, :] & lane_valid & moving
    cos_align = yaw.cos() * unit[..., 0] + yaw.sin() * unit[..., 1]
    # Matches offline pseudo-GT DDC criterion: |angle_diff| <= pi/3 (cos >= 0.5).
    step_ok = (cos_align >= 0.5) | (~active)
    ddc = step_ok.all(-1)
    ddc_valid = active.any(-1)
    penalty = torch.where(active, F.relu(0.5 - cos_align).square(), torch.zeros_like(cos_align))
    ddc_loss = (penalty.sum(-1) / active.sum(-1).clamp_min(1)).mean(-1)
    return dict(ddc=ddc, ddc_valid=ddc_valid, ddc_loss=ddc_loss)
