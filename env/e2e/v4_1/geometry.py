"""Shared train/replay geometry for the 200 m NAVSIM sidecar."""

import numpy as np

EXTENT = (-20, 200, -60, 60)
RESOLUTION = .25
SHAPE = (480, 880)
CACHE = 'work_dirs/navsim/v45_gt_200m'


def future_boxes(frames):
    """Current frame followed by the 8 future observations. No ID or count gate."""
    from env.navsim.build_road_sdf_v4 import Scene
    if len(frames) != 9:
        raise ValueError('Expected current + eight future frames')
    origin = Scene._build_ego_status(frames[0]).ego_pose
    c, s = np.cos(origin[2]), np.sin(origin[2])
    inverse = np.array([[c, -s], [s, c]])
    steps = []
    for frame in frames[1:]:
        pose = Scene._build_ego_status(frame).ego_pose
        c, s = np.cos(pose[2]), np.sin(pose[2])
        boxes = np.asarray(frame['anns']['gt_boxes']).reshape(-1, 7)
        boxes = boxes[np.isfinite(boxes).all(1) & (boxes[:, 3:6] > 0).all(1)]
        xy = (boxes[:, :2] @ np.array([[c, s], [-s, c]]) + pose[:2] - origin[:2]) @ inverse
        yaw = boxes[:, 6].astype(np.float64) + pose[2] - origin[2]
        steps.append(np.column_stack((xy, boxes[:, 3:5],
                                      np.arctan2(np.sin(yaw), np.cos(yaw)))).astype(np.float32))
    return steps


def padded(steps, size):
    """Slot indices are local to a timestep. All V4 losses reduce over this axis."""
    boxes = np.zeros((size, 8, 5), np.float32)
    valid = np.zeros((size, 8), bool)
    for t, step in enumerate(steps):
        boxes[:len(step), t] = step
        valid[:len(step), t] = True
    return boxes, valid


def raster(city, pose):
    from env.navsim import build_road_sdf_v4 as road
    polys, tree = road.MAPS[city]
    x, y, h = pose
    c, s = np.cos(h), np.sin(h)
    rot = np.array([[c, -s], [s, c]])
    left, right, bottom, top = EXTENT
    corners = np.array([[a, b] for a in (left, right) for b in (bottom, top)])
    world = corners @ rot.T + [x, y]
    area = road.sh.box(*world.min(0), *world.max(0))
    mask = np.zeros(SHAPE, np.uint8)
    patch = np.empty_like(mask)
    for idx in tree.query(area, predicate='intersects'):
        for poly in road.sh.get_parts(polys[idx]):
            assert poly.geom_type == 'Polygon'
            patch.fill(0)
            for k, ring in enumerate([poly.exterior, *poly.interiors]):
                xy = (np.asarray(ring.coords)[:, :2] - pose[:2]) @ rot
                uv = np.rint((xy - [left, bottom]) / RESOLUTION - .5).astype(np.int32)
                road.cv2.fillPoly(patch, [uv], int(k == 0))
            mask |= patch
    return road.edt(mask.astype(bool)), bool(mask.any())
