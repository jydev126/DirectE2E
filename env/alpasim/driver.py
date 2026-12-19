"""NuPlan/MTGS EgoDriver, with a callable (features -> [8,3] rear-axle SE2) policy."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import cv2
import grpc
import numpy as np
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import egodriver_pb2 as pb
from alpasim_grpc.v0 import egodriver_pb2_grpc as rpc
from scipy.spatial.transform import Rotation

CAMERAS = tuple("CAM_" + name for name in ("F0", "L0", "L1", "L2", "R0", "R1", "R2", "B0"))
DT = 500_000


def pose(message):
    q, t = message.quat, message.vec
    quat = np.array([q.x, q.y, q.z, q.w])
    if abs(np.linalg.norm(quat) - 1) > 1e-4 or not np.isfinite([*quat, t.x, t.y, t.z]).all():
        raise ValueError("Invalid pose")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quat).as_matrix()
    result[:3, 3] = t.x, t.y, t.z
    return result


def planar(transform):
    yaw = np.arctan2(transform[1, 0], transform[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(
        [[c, -s, 0, transform[0, 3]], [s, c, 0, transform[1, 3]], [0, 0, 1, 0], [0, 0, 0, 1]]
    )


def calibration(camera):
    spec = camera.intrinsics
    if spec.WhichOneof("camera_param") != "opencv_pinhole_param" or spec.WhichOneof(
        "external_distortion"
    ):
        raise ValueError("Expected MTGS OpenCV pinhole")
    p = spec.opencv_pinhole_param
    k1, k2, k3, k4, k5, k6 = p.radial_coeffs
    p1, p2 = p.tangential_coeffs
    d = np.array([k1, k2, p1, p2, k3, k4, k5, k6, *p.thin_prism_coeffs])
    k = np.array(
        [
            [p.focal_length_x, 0, p.principal_point_x],
            [0, p.focal_length_y, p.principal_point_y],
            [0.0, 0.0, 1.0],
        ]
    )
    if (
        min(k[0, 0], k[1, 1], spec.resolution_h, spec.resolution_w) <= 0
        or not np.isfinite([*k.flat, *d]).all()
    ):
        raise ValueError("Invalid calibration")
    # MTGS artifact_adapter writes sensor2ego into the misleadingly named field.
    return (spec.resolution_h, spec.resolution_w), k, d, pose(camera.rig_to_camera)


def command(waypoints):
    # The challenge sends forward route waypoints in the current rig, typically at 40-80 m.
    path = np.array([(p.x, p.y, p.z) for p in waypoints], dtype=float).reshape(-1, 3)
    # Challenge RouteGenerator right-pads short polylines with NaN triplets.
    padding = np.isnan(path).all(1)
    if padding.any():
        start = int(padding.argmax())
        if not padding[start:].all():
            raise ValueError("Interior padding in route")
        path = path[:start]
    path = path[:, :2]
    if not np.isfinite(path).all():
        raise ValueError("Invalid route")
    label = 3
    if len(path) and np.linalg.norm(path[-1]) > 1e-3:
        angle = np.arctan2(path[-1, 1], path[-1, 0])
        label = 1 if abs(angle) <= np.deg2rad(20) else (0 if angle > 0 else 2)
    return np.eye(4, dtype=np.float32)[label]


def exposure_motion(states, start, end):
    """MTGS uses the shutter-open pose. Resolve it in the shutter-close rear axle."""
    if start > end or end not in states:
        raise ValueError("Invalid exposure interval")
    if start == end:
        return np.eye(4)
    before = max((t for t in states if t <= start), default=None)
    if before is None or end - before > DT:
        raise ValueError("Missing egomotion at exposure start")
    after = min(t for t in states if start <= t <= end)
    opened = planar(states[before][0])
    if before != after:
        right = planar(states[after][0])
        frac = (start - before) / (after - before)
        # Interpolate xy in the map frame and yaw along the shorter arc.
        relative = opened[:2, :2].T @ right[:2, :2]
        angle = frac * np.arctan2(relative[1, 0], relative[0, 0])
        c, s = np.cos(angle), np.sin(angle)
        opened[:2, :2] = opened[:2, :2] @ [[c, -s], [s, c]]
        opened[:2, 3] += frac * (right[:2, 3] - opened[:2, 3])
    return np.linalg.inv(planar(states[end][0])) @ opened


def v4_features(rgb, cameras, ego_to_current, status, nav, camera_motion=None):
    """Same rectification, width scaling and top crop as env.navsim.data.features."""
    result = np.empty((4, 8, 3, 256, 704), dtype=np.uint8)
    intrinsics, extrinsics = [], []
    for i, (shape, k, d, c2e) in enumerate(cameras):
        h, w = shape
        scale = 704 / w
        adjusted = np.array([[scale, 0, 0], [0, scale, 256 - round(h * scale)], [0, 0, 1.0]]) @ k
        maps = cv2.initUndistortRectifyMap(k, d, None, adjusted, (704, 256), cv2.CV_16SC2)
        for j in range(4):
            result[j, i] = cv2.remap(rgb[j][i], *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
        intrinsics.append(adjusted)
        extrinsics.append(c2e)
    mounts = np.asarray(extrinsics)
    aligned = np.stack([mounts] * 4) if camera_motion is None else camera_motion[:, None] @ mounts
    return dict(
        images=result,
        intrinsics=np.array([intrinsics] * 4, np.float32),
        camera_to_ego=aligned.astype(np.float32),
        ego_to_current=np.asarray(ego_to_current, np.float32),
        ego_status=np.asarray(status, np.float32),
        command=nav,
    )


def v4l_features(
    rgb,
    cameras,
    ego_to_current,
    status,
    nav,
    camera_motion=None,
    *,
    front_hw=(736, 1280),
    other_hw=(368, 640),
):
    """Same isotropic resize + minimal crop rectification as env.e2e.v4l_data.v4l_features."""
    front = np.empty((4, 1, 3, *front_hw), dtype=np.uint8)
    other = np.empty((4, 7, 3, *other_hw), dtype=np.uint8)
    intrinsics, extrinsics = [], []
    for i, (shape, k, d, c2e) in enumerate(cameras):
        h_in, w_in = shape
        h_out, w_out = front_hw if i == 0 else other_hw
        scale = max(w_out / float(w_in), h_out / float(h_in))
        crop_x = 0.5 * (w_in * scale - w_out)
        crop_y = 0.75 * (h_in * scale - h_out)
        affine = np.array(
            [
                [scale, 0.0, 0.5 * scale - crop_x - 0.5],
                [0.0, scale, 0.5 * scale - crop_y - 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        adjusted = affine @ np.asarray(k, dtype=np.float64)
        maps = cv2.initUndistortRectifyMap(
            np.asarray(k, dtype=np.float64),
            np.asarray(d, dtype=np.float64),
            None,
            adjusted,
            (w_out, h_out),
            cv2.CV_16SC2,
        )
        for j in range(4):
            rect = cv2.remap(rgb[j][i], *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
            if i == 0:
                front[j, 0] = rect
            else:
                other[j, i - 1] = rect
        intrinsics.append(adjusted)
        extrinsics.append(c2e)
    mounts = np.asarray(extrinsics)
    aligned = np.stack([mounts] * 4) if camera_motion is None else camera_motion[:, None] @ mounts
    return dict(
        front=front,
        images=other,
        intrinsics=np.array([intrinsics] * 4, np.float32),
        camera_to_ego=aligned.astype(np.float32),
        ego_to_current=np.asarray(ego_to_current, np.float32),
        ego_status=np.asarray(status, np.float32),
        command=nav,
    )


def make_transform(cfg=None):
    if cfg and cfg.get("arch_version") == "v4l":
        spec = cfg["v4l"]
        front_hw = tuple(spec["front_hw"])
        other_hw = tuple(spec["other_hw"])
        return lambda rgb, cameras, ego_to_current, status, nav, camera_motion=None: v4l_features(
            rgb,
            cameras,
            ego_to_current,
            status,
            nav,
            camera_motion,
            front_hw=front_hw,
            other_hw=other_hw,
        )
    return v4_features


def constant_speed(features):
    result = np.zeros((8, 3))
    result[:, 0] = np.arange(1, 9) * 0.5 * features["ego_status"][0]
    return result


def response(now, rig, plan):
    plan = np.asarray(plan, dtype=float)
    if plan.shape != (8, 3) or not np.isfinite(plan).all():
        raise ValueError("Expected eight finite [x,y,yaw] poses")
    out = pb.DriveResponse()
    sampled = out.debug_info.sampled_trajectories.add()
    # Include the current pose as interpolation origin before the eight predictions.
    for i, (x, y, yaw) in enumerate(np.vstack([np.zeros(3), plan])):
        px, py, pz, _ = rig @ [x, y, 0.0, 1.0]
        q = (Rotation.from_matrix(rig[:3, :3]) * Rotation.from_euler("z", yaw)).as_quat()
        item = common.PoseAtTime(
            timestamp_us=now + i * DT,
            pose=common.Pose(
                vec=common.Vec3(x=px, y=py, z=pz), quat=common.Quat(x=q[0], y=q[1], z=q[2], w=q[3])
            ),
        )
        out.trajectory.poses.append(item)
        sampled.poses.append(item)
    return out


@dataclass
class Session:
    cameras: list
    images: dict = field(default_factory=dict)
    states: dict = field(default_factory=dict)
    routes: dict = field(default_factory=dict)
    previous: tuple | None = None

    def features(self, now, transform):
        times = range(now - 3 * DT, now + 1, DT)
        if any(t not in self.states or set(self.images.get(t, {})) != set(CAMERAS) for t in times):
            raise ValueError("Require four complete synchronized 2 Hz sweeps")
        if now not in self.routes:
            raise ValueError("Missing current route")
        current, status = self.states[now]
        history = [np.linalg.inv(planar(current)) @ planar(self.states[t][0]) for t in times]
        rgb, motion = [], []
        for t in times:
            starts = {row[0] for row in self.images[t].values()}
            if len(starts) != 1:
                raise ValueError("MTGS sweep has inconsistent exposure starts")
            motion.append(exposure_motion(self.states, starts.pop(), t))
            sweep = []
            for i, cam in enumerate(CAMERAS):
                bgr = cv2.imdecode(np.frombuffer(self.images[t][cam][1], np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != self.cameras[i][0]:
                    raise ValueError(f"Bad image {t}/{cam}")
                sweep.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            rgb.append(sweep)
        return transform(rgb, self.cameras, history, status, self.routes[now], np.stack(motion))


class Driver(rpc.EgodriverServiceServicer):
    """Use one RPC worker per process to serialize concurrent observation calls."""

    def __init__(self, policy=constant_speed, transform=v4_features, log=None):
        self.sessions = {}
        self.policy, self.transform, self.log = policy, transform, log

    def get_version(self, req, ctx):
        return common.VersionId(version_id="directe2e-1", grpc_api_version=API_VERSION_MESSAGE)

    def start_session(self, req, ctx):
        cams = req.rollout_spec.vehicle.available_cameras
        by_name = {c.logical_id: c for c in cams}
        if set(by_name) != set(CAMERAS) or len(cams) != 8 or req.session_uuid in self.sessions:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Require a new session and eight MTGS cameras")
        self.sessions[req.session_uuid] = Session([calibration(by_name[k]) for k in CAMERAS])
        return common.SessionRequestStatus()

    def close_session(self, req, ctx):
        del self.sessions[req.session_uuid]
        return common.Empty()

    def submit_image_observation(self, req, ctx):
        f = req.camera_image
        if f.logical_id not in CAMERAS or f.frame_start_us > f.frame_end_us:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Bad image timestamp or camera")
        sweep = self.sessions[req.session_uuid].images.setdefault(f.frame_end_us, {})
        if f.logical_id in sweep:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Duplicate camera timestamp")
        sweep[f.logical_id] = f.frame_start_us, f.image_bytes
        return common.Empty()

    def submit_egomotion_observation(self, req, ctx):
        states = self.sessions[req.session_uuid].states
        for item, d in zip(req.trajectory.poses, req.dynamic_states, strict=True):
            v, a = d.linear_velocity, d.linear_acceleration
            status = [v.x, v.y, a.x, a.y]
            if not np.isfinite(status).all():
                ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Nonfinite ego state")
            states[item.timestamp_us] = pose(item.pose), status
        return common.Empty()

    def submit_route(self, req, ctx):
        self.sessions[req.session_uuid].routes[req.route.timestamp_us] = command(req.route.waypoints)
        return common.Empty()

    def submit_recording_ground_truth(self, req, ctx):
        # Ground truth must never enter the policy.
        return common.Empty()

    def drive(self, req, ctx):
        s, now = self.sessions[req.session_uuid], req.time_now_us
        if req.time_query_us - now != DT:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Expected 0.5 s controller interval")
        try:
            features = s.features(now, self.transform)
        except ValueError as exc:
            ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        current = s.states[now][0]
        plan = np.asarray(self.policy(features))
        result = response(now, current, plan)
        entry = dict(
            session=req.session_uuid,
            now_us=now,
            image_start_us=[s.images[t][CAMERAS[0]][0] for t in range(now - 3 * DT, now + 1, DT)],
            plan=plan.tolist(),
            estimated_rig=current.tolist(),
            command=int(s.routes[now].argmax()),
            ego_status=s.states[now][1],
        )
        if s.previous is not None:
            t, origin, expected = s.previous
            if t + DT != now:
                ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "Discontinuous policy time")
            delta = np.linalg.inv(planar(origin)) @ planar(current)
            actual = [delta[0, 3], delta[1, 3], np.arctan2(delta[1, 0], delta[0, 0])]
            error = actual - expected
            error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
            entry.update(
                previous_first_point=expected.tolist(), estimated_motion=actual, error=error.tolist()
            )
        if self.log:
            self.log.mkdir(parents=True, exist_ok=True)
            key = sha256(req.session_uuid.encode()).hexdigest()[:20]
            with (self.log / f"{key}.jsonl").open("a") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
        s.previous = (now, current, plan[0].copy())
        for d in (s.states, s.images, s.routes):
            for k in list(d):
                # Keep the pose bracketing the next history window's first exposure.
                if k < now - 3 * DT or (d is not s.states and k == now - 3 * DT):
                    del d[k]
        return result


def server(driver, port):
    svc = grpc.server(
        ThreadPoolExecutor(max_workers=1), options=[("grpc.max_receive_message_length", 32 << 20)]
    )
    rpc.add_EgodriverServiceServicer_to_server(driver, svc)
    bound = svc.add_insecure_port(f"127.0.0.1:{port}")
    svc.start()
    return svc, bound


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=6789)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--policy", choices=["dummy", "v4"], default="dummy")
    args = p.parse_args()
    cv2.setNumThreads(1)
    policy = constant_speed
    if args.policy == "v4":
        from .v4 import V4

        policy = V4()
    try:
        service, _ = server(Driver(policy, log=args.log), args.port)
        service.wait_for_termination()
    finally:
        if args.policy == "v4":
            policy.close()
