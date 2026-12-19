"""Single-scene challenge runtime client for the mainline gRPC services."""

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import grpc
import numpy as np
import yaml
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import controller_pb2 as cp
from alpasim_grpc.v0 import controller_pb2_grpc as crpc
from alpasim_grpc.v0 import traffic_pb2 as tp
from alpasim_grpc.v0 import traffic_pb2_grpc as trpc
from alpasim_grpc.v0.logging_pb2 import LogEntry, RolloutMetadata
from alpasim_runtime.camera_catalog import CameraCatalog
from alpasim_runtime.config import SimulationConfig
from alpasim_runtime.event_loop import _build_traffic_session_trajectory
from alpasim_runtime.services.sensorsim_service import SensorsimService
from alpasim_runtime.services.traffic_service import TrafficService
from alpasim_runtime.unbound_rollout import UnboundRollout
from alpasim_utils.geometry import (
    pose_to_grpc,
    trajectory_from_grpc,
    trajectory_to_grpc,
)
from eval.schema import EvalConfig
from omegaconf import OmegaConf

from .driver import DT
from .scene import BASE, PILOT, PRESET, load


def configs():
    # Keep challenge timing except for 3 full 2 Hz history intervals.
    sim = OmegaConf.merge(
        OmegaConf.structured(SimulationConfig),
        BASE["runtime"]["simulation_config"],
        dict(force_gt_duration_us=3 * DT, skip_driver_during_force_gt=True),
    )
    defaults = yaml.safe_load((PRESET.parents[1] / "base_config.yaml").read_text())
    evaluation = OmegaConf.merge(
        OmegaConf.structured(EvalConfig),
        defaults["eval"],
        BASE["eval"],
        dict(video=dict(render_video=False)),
    )
    assert sim.control_timestep_us == DT and sim.n_rollouts == 1 and not sim.send_recording_ground_truth
    assert not any(
        [
            evaluation.database.upload_metadata,
            evaluation.database.upload_leaderboard,
            evaluation.database.upload_full_metrics,
        ]
    )
    return sim, evaluation


def traffic_request(session, scene, ego, aabb, actors, handover):
    # v0.54 map_id and v0.57 scene_id have identical wire type and field number.
    req = tp.TrafficSessionRequest(
        session_uuid=session, map_id=scene, random_seed=0, handover_time_us=handover
    )
    req.logged_object_trajectories.add(
        object_id="EGO", aabb=aabb.to_grpc(), trajectory=trajectory_to_grpc(ego)
    )
    for name, item in actors.items():
        req.logged_object_trajectories.add(
            object_id=name,
            aabb=item.aabb.to_grpc(),
            is_static=item.is_static,
            trajectory=trajectory_to_grpc(item.trajectory),
        )
    return req


class Traffic(TrafficService):
    """Send the complete NuPlan scene name. Handover follows the actual sensor timeline."""

    def __init__(self, address, handover):
        super().__init__(address)
        self.handover = handover
        self.entries = {}

    async def simulate_traffic(self, ego_aabb_pose_future, future_us):
        response = await super().simulate_traffic(ego_aabb_pose_future, future_us)
        self.entries.clear()
        for u in response.object_trajectory_updates:
            pts = u.trajectory.poses
            if len(pts) not in (1, 2) or pts[-1].timestamp_us != future_us:
                raise ValueError("Expected a query endpoint and at most one entry anchor")
            if len(pts) == 2:
                if not future_us - DT < pts[0].timestamp_us < future_us:
                    raise ValueError("Entry anchor outside the current traffic interval")
                self.entries[u.object_id] = trajectory_from_grpc(u.trajectory)
        return response

    async def _initialize_session(self, session_info):
        cfg = session_info.session_config
        self._traffic_objs = cfg.traffic_objs
        req = traffic_request(
            session_info.uuid,
            cfg.scene_id,
            cfg.gt_ego_aabb_trajectory,
            cfg.ego_aabb,
            cfg.traffic_objs,
            self.handover,
        )
        await session_info.broadcaster.broadcast(LogEntry(traffic_session_request=req))
        await self.stub.start_session(req, timeout=180)


class ExposureSensors(SensorsimService):
    """Preserve first-exposure anchors dropped by the endpoint-only physics event."""

    traffic: Traffic

    def construct_rgb_render_request(
        self,
        ego_trajectory,
        traffic_trajectories,
        camera,
        trigger,
        scene_id,
        image_format,
        ego_mask_id=None,
    ):
        start, end = trigger.time_range_us.start, trigger.time_range_us.stop
        tracks = dict(traffic_trajectories)
        for name, pair in self.traffic.entries.items():
            if tuple(pair.timestamps_us) != (start, end):
                raise ValueError(f"Missing exact entry exposure for {name}")
            current = tracks[name]
            if end not in current.time_range_us:
                raise ValueError(f"Missing committed traffic endpoint for {name}")
            np.testing.assert_allclose(
                current.interpolate_pose(end).vec3,
                pair.last_pose.vec3,
                atol=1e-5,
                rtol=0,
            )
            if start not in current.time_range_us:
                tracks[name] = pair
        return super().construct_rgb_render_request(
            ego_trajectory, tracks, camera, trigger, scene_id, image_format, ego_mask_id
        )


@contextmanager
def services(out, manifest=PILOT):
    out.mkdir(parents=True, exist_ok=False)
    port = out / "port"
    command = [
        "bash",
        "env/alpasim/mode.sh",
        "services",
        "-m",
        "env.alpasim.services",
        str(out),
        "--manifest",
        str(manifest),
    ]
    with (out / "services.log").open("w") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic() + 900
            while not port.exists() or not port.stat().st_size:
                if proc.poll() is not None or time.monotonic() > until:
                    raise RuntimeError(f"Service startup failed, see {stream.name}")
                time.sleep(0.5)
            yield f"127.0.0.1:{int(port.read_text())}"
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)


def unbound(scene, data, out, renderer, versions):
    sim, evaluation = configs()
    rollout = UnboundRollout.create(
        simulation_config=sim,
        scene_id=scene,
        data_source=data,
        renderer_service=renderer,
        rollouts_dir=str(out / "rollouts"),
        version_ids=versions,
    )
    print(
        "timing",
        rollout.render_start_timestamp_us,
        rollout.closed_loop_start_us,
        rollout.end_timestamp_us,
    )
    return rollout, evaluation


def cpu_check(out):
    if os.environ["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("CPU only")
    scene = json.loads(PILOT.read_text())["scenes"][0]
    data = load(scene)
    renderer = SensorsimService("", False, CameraCatalog(None))
    rollout, _ = unbound(scene, data, out, renderer, RolloutMetadata.VersionIds())
    sid = str(rollout.rollout_uuid)
    with services(out) as address, grpc.insecure_channel(address) as channel:
        control = crpc.VDCServiceStub(channel)
        traffic = trpc.TrafficServiceStub(channel)
        print(control.get_version(common.Empty()), traffic.get_metadata(common.Empty()))
        control.start_session(cp.VDCSessionRequest(session_uuid=sid), timeout=60)
        now = rollout.closed_loop_start_us
        req = cp.RunControllerAndVehicleModelRequest(
            session_uuid=sid,
            future_time_us=now + DT,
            coerce_dynamic_state=True,
            pose_reporting_interval_us=100000,
        )
        req.state.timestamp_us = now
        req.state.pose.quat.w = 1
        req.state.state.linear_velocity.x = 5
        for i in range(9):
            pt = req.planned_trajectory_in_rig.poses.add(timestamp_us=now + i * DT)
            pt.pose.quat.w = 1
            pt.pose.vec.x = 2.5 * i
        res = control.run_controller_and_vehicle(req, timeout=120)
        pos = res.states[-1].pose_local_to_rig.vec
        assert res.states[-1].timestamp_us == now + DT and abs(pos.x - 2.5) < 0.1 and abs(pos.y) < 0.01
        print("SQP straight", len(res.states), pos)
        control.close_session(cp.VDCSessionCloseRequest(session_uuid=sid))
        ego = _build_traffic_session_trajectory(rollout)
        start = traffic_request(sid, scene, ego, rollout.ego_aabb, rollout.traffic_objs, now)
        traffic.start_session(start, timeout=180)
        for i in range(1, 6):
            t = rollout.render_start_timestamp_us + i * DT
            req = tp.TrafficRequest(session_uuid=sid, time_query_us=t)
            req.object_trajectory_updates.add(object_id="EGO").trajectory.poses.add(
                timestamp_us=t, pose=pose_to_grpc(ego.interpolate_pose(t))
            )
            updates = traffic.simulate(req, timeout=180).object_trajectory_updates
            assert updates and len({u.object_id for u in updates}) == len(updates)
            changed = []
            for u in updates:
                assert u.trajectory.poses[-1].timestamp_us == t
                actor = rollout.traffic_objs[u.object_id]
                pt = u.trajectory.poses[-1].pose.vec
                if not actor.is_static and t in actor.trajectory.time_range_us:
                    changed.append(
                        np.linalg.norm(actor.trajectory.interpolate_pose(t).vec3[:2] - [pt.x, pt.y])
                    )
            print(
                t,
                len(updates),
                "dynamic",
                len(changed),
                "max displacement vs log",
                max(changed, default=0),
            )
            if t > now:
                assert changed and np.isfinite(changed).all() and max(changed) > 0.001
        traffic.close_session(tp.TrafficSessionCloseRequest(session_uuid=sid))
    print("PASS CPU service wire + real scene, no renderer")


if __name__ == "__main__":
    import sys

    cpu_check(Path(os.environ["ALPASIM_RUNTIME"]) / sys.argv[1])
