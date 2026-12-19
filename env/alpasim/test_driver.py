"""Loopback transport and frame checks. No simulation, model, or GPU."""

import json
import tempfile
import unittest
from pathlib import Path

from .driver import (
    CAMERAS,
    DT,
    Driver,
    command,
    common,
    constant_speed,
    cv2,
    exposure_motion,
    grpc,
    np,
    pb,
    pose,
    response,
    rpc,
    server,
)


class TestDriver(unittest.TestCase):
    def test_exposure(self):
        def state(deg, x):
            theta = np.deg2rad(deg)
            c, s = np.cos(theta), np.sin(theta)
            p = np.eye(4)
            p[:2, :2], p[0, 3] = [[c, -s], [s, c]], x
            return p, None

        states = {0: state(179, 2), DT: state(-179, 0), DT + 1: state(30, 300)}
        actual = states[DT][0] @ exposure_motion(states, DT // 2, DT)
        np.testing.assert_allclose(actual, state(180, 1)[0], atol=1e-12)
        np.testing.assert_array_equal(exposure_motion(states, DT, DT), np.eye(4))
        with self.assertRaises(ValueError):
            exposure_motion(states, -1, DT)
        with self.assertRaises(ValueError):
            exposure_motion(states, DT + 1, DT)

    def test_tracking(self):
        from .evidence import errors

        a = pose(response(0, np.eye(4), np.tile([1, 2, np.pi / 2], (8, 1))).trajectory.poses[-1].pose)
        b = a.copy()
        b[1, 3] += 3
        c = b.copy()
        c[1, 3] += 2
        plan = np.tile([2.0, 0.0, 0.0], (8, 1))
        rows = errors({0: plan, DT: plan}, {0: a, DT: b}, {DT: b, 2 * DT: c})
        self.assertEqual([len(r["horizons"]) for r in rows], [2, 1])
        np.testing.assert_allclose(rows[0]["horizons"][0]["error"], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(rows[1]["horizons"][0]["error"], 0.0, atol=1e-6)

    def test_rpc(self):
        observed = []

        def policy(x):
            observed.append(x)
            return constant_speed(x)

        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory() as tmp:
            svc, port = server(Driver(policy, log=Path(tmp)), 0)
            try:
                with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
                    client = rpc.EgodriverServiceStub(channel)
                    self.assertTrue(client.get_version(common.Empty(), timeout=10).version_id)
                    sid = "unit"
                    req = pb.DriveSessionRequest(session_uuid=sid)
                    for i, name in enumerate(CAMERAS):
                        cam = req.rollout_spec.vehicle.available_cameras.add(logical_id=name)
                        cam.rig_to_camera.quat.w = 1
                        cam.rig_to_camera.vec.x = i
                        spec = cam.intrinsics
                        spec.logical_id, spec.resolution_h, spec.resolution_w = name, 396, 704
                        p = spec.opencv_pinhole_param
                        p.focal_length_x = p.focal_length_y = 500
                        p.principal_point_x, p.principal_point_y = 352, 198
                        p.radial_coeffs.extend([0] * 6)
                        p.tangential_coeffs.extend([0] * 2)
                        p.thin_prism_coeffs.extend([0] * 4)
                    client.start_session(req)
                    for step in range(5):
                        t = 1_000_000 + step * DT
                        msg = pb.RolloutEgoTrajectory(session_uuid=sid)
                        if step == 0:
                            initial = msg.trajectory.poses.add(timestamp_us=t - 17_000).pose
                            initial.vec.x, initial.vec.y, initial.vec.z = 10, 19.932, 3
                            initial.quat.w = initial.quat.z = 2**-0.5
                            msg.dynamic_states.add().linear_velocity.x = 4
                        pt = msg.trajectory.poses.add(timestamp_us=t).pose
                        pt.vec.x, pt.vec.y, pt.vec.z = 10, 20 + step * 2, 3
                        pt.quat.w = pt.quat.z = 2**-0.5
                        state = msg.dynamic_states.add()
                        state.linear_velocity.x = 4
                        state.linear_acceleration.y = -0.2
                        client.submit_egomotion_observation(msg)
                        route = pb.RouteRequest(session_uuid=sid)
                        route.route.timestamp_us = t
                        route.route.waypoints.add(x=40, y=30)
                        client.submit_route(route)
                        for i in reversed(range(8)):
                            msg = pb.RolloutCameraImage(session_uuid=sid)
                            frame = msg.camera_image
                            frame.frame_end_us, frame.frame_start_us = t, t - 17_000
                            frame.logical_id = CAMERAS[i]
                            bgr = np.full((396, 704, 3), [i, step, 109], np.uint8)
                            frame.image_bytes = cv2.imencode(".png", bgr)[1].tobytes()
                            client.submit_image_observation(msg)
                        query = pb.DriveRequest(session_uuid=sid, time_now_us=t, time_query_us=t + DT)
                        if step < 3:
                            with self.assertRaises(grpc.RpcError) as exc:
                                client.drive(query)
                            self.assertEqual(exc.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                            continue
                        pts = client.drive(query).trajectory.poses
                        self.assertEqual([p.timestamp_us for p in pts], [t + i * DT for i in range(9)])
                        np.testing.assert_allclose([p.pose.vec.x for p in pts], 10)
                        np.testing.assert_allclose(
                            [p.pose.vec.y for p in pts], 20 + step * 2 + 2 * np.arange(9)
                        )
                        features = observed[-1]
                        self.assertEqual(features["images"].shape, (4, 8, 3, 256, 704))
                        np.testing.assert_array_equal(
                            features["images"][0, 5, :, 100, 200], [109, step - 3, 5]
                        )
                        np.testing.assert_allclose(
                            features["camera_to_ego"][:, :, 0, 3],
                            np.tile(np.arange(8) - 0.068, (4, 1)),
                            atol=2e-6,
                        )
                        np.testing.assert_allclose(
                            features["ego_to_current"][:, 0, 3], [-6, -4, -2, 0], atol=1e-5
                        )
                        np.testing.assert_allclose(features["ego_status"], [4, 0, 0, -0.2])
                        np.testing.assert_array_equal(features["command"], [1, 0, 0, 0])
                        self.assertEqual(features["intrinsics"][0, 0, 1, 2], 58)
                    client.close_session(pb.DriveSessionCloseRequest(session_uuid=sid))
                records = next(Path(tmp).glob("*.jsonl")).read_text().splitlines()
                self.assertEqual(len(records), 2)
                np.testing.assert_allclose(json.loads(records[-1])["error"], 0, atol=1e-5)
            finally:
                svc.stop(0).wait()

    def test_seed_vectors(self):
        from .scene import body_to_local

        # Positive 90 deg heading rotates forward to world +y, left to -x.
        yaw = np.array([np.pi / 2, -np.pi / 2])
        v = np.array([[4.0, 1.0, 0.0], [6.0, -2.0, 0.0]])
        world = body_to_local(v, yaw)
        np.testing.assert_allclose(world, [[-1.0, 4.0, 0.0], [-2.0, -6.0, 0.0]], atol=1e-8)
        np.testing.assert_allclose(body_to_local(world, -yaw), v, atol=1e-8)
        a = np.array([[0.1, -0.3, 0.0], [0.2, 0.5, 0.0]])
        np.testing.assert_allclose(body_to_local(a, yaw), [[0.3, 0.1, 0.0], [0.5, -0.2, 0.0]], atol=1e-8)

    def test_signs(self):
        for y, expected in ((0, 1), (-40, 2), (40, 0)):
            self.assertEqual(command([common.Vec3(x=40, y=y)]).argmax(), expected)
        self.assertEqual(command([]).argmax(), 3)
        pad = common.Vec3(x=np.nan, y=np.nan, z=np.nan)
        left = common.Vec3(x=40, y=30)
        self.assertEqual(command([pad, pad]).argmax(), 3)
        self.assertEqual(command([left, pad]).argmax(), 0)
        for bad in ([pad, left], [common.Vec3(x=np.nan)], [common.Vec3(y=np.inf)]):
            with self.assertRaises(ValueError):
                command(bad)
        plan = np.tile([2, 1, np.pi / 2], (8, 1))
        end = pose(response(0, np.eye(4), plan).trajectory.poses[-1].pose)
        np.testing.assert_allclose(end[:2, :], [[0, -1, 0, 2], [1, 0, 0, 1]], atol=1e-6)
        with self.assertRaises(ValueError):
            response(0, np.eye(4), np.full((8, 3), np.nan))


if __name__ == "__main__":
    unittest.main(verbosity=2)
