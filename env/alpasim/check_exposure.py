"""Check exposure geometry against ASL. Replay recorded V4 plans without another inference."""

import asyncio
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from alpasim_utils.logs import async_read_pb_log

from .driver import CAMERAS, DT, Driver, constant_speed, planar, pose


async def check(run):
    meta = yaml.safe_load((run / "run_metadata.yaml").read_text())
    if (
        os.environ["CUDA_VISIBLE_DEVICES"]
        or meta["policy"] not in {"dummy", "v4"}
        or meta["cameras"] != "MTGS"
    ):
        raise ValueError("CPU replay requires a real MTGS log")
    (asl,) = run.glob("rollouts/*/*/rollout.asl")
    cv2.setNumThreads(1)
    last_input = {}
    plans = {}
    if meta["policy"] == "v4":
        (trace,) = (run / "driver").glob("*.jsonl")
        for row in trace.read_text().splitlines():
            rec = json.loads(row)
            if rec["now_us"] in plans:
                raise ValueError("Duplicate V4 decision")
            plans[rec["now_us"]] = rec["plan"]

    def policy(features):
        last_input.update(features)
        if meta["policy"] == "v4":
            return np.asarray(plans.pop(now))
        return constant_speed(features)

    driver = Driver(policy)
    receive = {
        "driver_session_request": driver.start_session,
        "driver_camera_image": driver.submit_image_observation,
        "driver_ego_trajectory": driver.submit_egomotion_observation,
        "route_request": driver.submit_route,
    }
    frames, decisions, used = {}, [], set()
    reply = None
    verified = 0
    async for entry in async_read_pb_log(str(asl), raise_on_malformed=True):
        kind = entry.WhichOneof("log_entry")
        if kind in receive:
            receive[kind](getattr(entry, kind), None)
        elif kind == "aggregated_render_request":
            for q in entry.aggregated_render_request.rgb_requests:
                key = q.frame_end_us, q.camera_intrinsics.logical_id
                if key in frames:
                    raise ValueError("Duplicate camera")
                frames[key] = q
        elif kind == "driver_request":
            req = entry.driver_request
            if reply is not None:
                raise ValueError("Missing original response")
            now = req.time_now_us
            reply = driver.drive(req, None)
            current = planar(driver.sessions[req.session_uuid].states[now][0])
            errors, shifts, durations = [], [], []
            for j, t in enumerate(range(now - 3 * DT, now + 1, DT)):
                for i, cam in enumerate(CAMERAS):
                    q = frames[t, cam]
                    used.add((t, cam))
                    opened = planar(pose(q.ego_pose.start_pose))
                    closed = planar(pose(q.ego_pose.end_pose))
                    durations.append(t - q.frame_start_us)
                    shifts.append(np.linalg.norm((opened - closed)[:2, 3]))
                    # Independent reference from the runtime's actual sensor-pose pair.
                    sensor = pose(q.sensor_pose.start_pose)
                    expected = (
                        np.linalg.inv(current)
                        @ opened
                        @ np.linalg.inv(pose(q.ego_pose.start_pose))
                        @ sensor
                    )
                    actual = last_input["ego_to_current"][j] @ last_input["camera_to_ego"][j, i]
                    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
                    errors.append(np.linalg.norm((actual - expected)[:2, 3]))
            decisions.append(
                dict(
                    time_us=now,
                    projections=len(errors),
                    exposure_us=sorted(set(durations)),
                    raw_rig_displacement_m=[min(shifts), max(shifts)],
                    aligned_max_camera_error_m=max(errors),
                )
            )
        elif kind == "driver_return":
            if reply is None or reply.trajectory != entry.driver_return.trajectory:
                raise ValueError("Driver plan differs from ASL")
            verified += 1
            reply = None
    if reply is not None or plans or not verified or len(decisions) != verified:
        raise ValueError("Incomplete ASL")
    print(
        json.dumps(
            dict(
                asl=str(asl),
                policy=meta["policy"],
                **{
                    "identical_dummy_plans"
                    if meta["policy"] == "dummy"
                    else "identical_recorded_v4_plans": verified
                },
                unique_camera_frames=len(used),
                projections=sum(d["projections"] for d in decisions),
                decisions=decisions,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1])))
