"""Audit gRPC messages saved by the challenge runtime. No synthetic filling of inactive tracks."""

import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
from alpasim_utils.logs import async_read_pb_log

from .driver import DT, command, pose


def dynamics(samples):
    rows = []
    times = sorted(samples)
    for prev, t, nxt in zip(times, times[1:], times[2:]):
        p, v, a = samples[t]
        before, after = samples[prev][0], samples[nxt][0]
        dt1, dt2 = (t - prev) * 1e-6, (nxt - t) * 1e-6
        v0 = (p[:3, 3] - before[:3, 3]) / dt1
        v1 = (after[:3, 3] - p[:3, 3]) / dt2
        world = (dt2 * v0 + dt1 * v1) / (dt1 + dt2)
        acc = 2 * (v1 - v0) / (dt1 + dt2)
        yaw = np.rad2deg(np.arctan2(p[1, 0], p[0, 0]))
        row = dict(t=t, yaw_deg=yaw)
        for label, reported, diff in [("v", v, world), ("a", a, acc)]:
            local = p[:3, :3].T @ diff
            row[label] = dict(
                grpc=reported.tolist(),
                world=diff[:2].tolist(),
                rig=local[:2].tolist(),
                rig_error=np.linalg.norm(local[:2] - reported),
                world_error=np.linalg.norm(diff[:2] - reported),
            )
        rows.append(row)
    return rows


def summarize(positions):
    times = sorted(positions)
    values = np.stack([positions[t] for t in times])
    steps = np.diff(times)
    xy = values[:, :2, 3]
    vel = np.diff(xy, axis=0) / (steps[:, None] * 1e-6)
    angle = np.unwrap(np.arctan2(values[:, 1, 0], values[:, 0, 0]))
    return dict(
        n=len(times),
        start=times[0],
        end=times[-1],
        max_dt_us=int(max(steps, default=0)),
        max_delta_xy_m=max(np.linalg.norm(np.diff(xy, axis=0), axis=1), default=0.0),
        max_delta_z_m=max(abs(np.diff(values[:, 2, 3])), default=0.0),
        max_speed_m_s=max(np.linalg.norm(vel, axis=1), default=0.0),
        max_dv_m_s=max(np.linalg.norm(np.diff(vel, axis=0), axis=1), default=0.0),
        max_dyaw_deg=max(abs(np.rad2deg(np.diff(angle))), default=0.0),
    )


async def audit(directory):
    out = directory.parents[2]
    reports, data, routes, returned, logged, requests = {}, {}, {}, {}, {}, []
    first = None
    anchors = {}
    async for e in async_read_pb_log(str(directory / "rollout.asl"), raise_on_malformed=True):
        if e.HasField("traffic_session_request"):
            first = e.traffic_session_request.handover_time_us
            for obj in e.traffic_session_request.logged_object_trajectories:
                if obj.object_id == "EGO":
                    continue
                pts = obj.trajectory.poses
                stamps = [pt.timestamp_us for pt in pts]
                assert stamps and obj.object_id not in logged and all(np.diff(stamps) > 0)
                logged[obj.object_id] = {pt.timestamp_us: pose(pt.pose) for pt in pts}
        if e.HasField("traffic_request"):
            requests.append(e.traffic_request.time_query_us)
        if e.HasField("traffic_return"):
            t = requests[-1]
            assert t not in returned
            returned[t] = {}
            for u in e.traffic_return.object_trajectory_updates:
                assert u.object_id in logged and u.object_id not in returned[t]
                points = u.trajectory.poses
                assert len(points) in (1, 2)
                if len(points) == 2:
                    anchor = points[0]
                    assert t - DT < anchor.timestamp_us < t
                    anchors[u.object_id, anchor.timestamp_us] = pose(anchor.pose)
                pt = points[-1]
                assert pt.timestamp_us == t
                returned[t][u.object_id] = pose(pt.pose)
        if e.HasField("driver_ego_trajectory"):
            msg = e.driver_ego_trajectory
            for p, state in zip(msg.trajectory.poses, msg.dynamic_states, strict=True):
                v, a = state.linear_velocity, state.linear_acceleration
                data[p.timestamp_us] = (pose(p.pose), np.array([v.x, v.y]), np.array([a.x, a.y]))
        if e.HasField("route_request"):
            r = e.route_request.route
            routes[r.timestamp_us] = int(command(r.waypoints).argmax())
    assert first and logged and returned and list(returned) == requests and all(np.diff(requests) == DT)
    logs = (out / "backend/services.log").read_text()
    modes = [
        (int(t), int(n), mode) for t, n, mode in re.findall(r"^traffic (\d+) (\d+) (\w+)$", logs, re.M)
    ]
    expect = [(t, len(returned[t]), "catk" if t > first else "context") for t in requests]
    predicted = [t for t in requests if t > first]
    forecasts = [
        int(t)
        for t in re.findall(
            r"catk_closed_loop_response: .*requested_ts_us=(\d+).*request_gap_us=0 .*forecast_steps=5 history_steps=16",
            logs,
        )
    ]
    assert modes == expect and predicted and forecasts == predicted, (modes, forecasts)
    rows = dynamics(data)
    commands = [routes[t - DT] for t in predicted]
    for name, source in logged.items():
        seen = {t: group[name] for t, group in returned.items() if name in group}
        active = {t for t in requests if min(source) <= t <= max(source)}
        reports[name] = dict(
            source=summarize(source),
            observed=summarize(seen) if seen else None,
            missing=sorted(active - seen.keys()),
            beyond_log=sorted(seen.keys() - active),
            xyz={t: p[:3, 3].tolist() for t, p in seen.items()},
        )
    snapshots = [json.loads(line) for line in (out / "backend/tracks.jsonl").read_text().splitlines()]
    assert [s["t"] for s in snapshots] == requests
    history = snapshots[-1]["tracks"]
    assert set(history) == set(logged)
    for (actor, stamp), anchor in anchors.items():
        seq = history[actor]
        idx = seq["t"].index(stamp)
        np.testing.assert_allclose(seq["xyz"][idx], anchor[:3, 3], atol=1e-5, rtol=0)
    for name, seq in history.items():
        poses = {}
        for t, xyz, angle in zip(seq["t"], seq["xyz"], seq["yaw"], strict=True):
            p = np.eye(4)
            p[:3, 3] = xyz
            p[:2, 0] = [np.cos(angle), np.sin(angle)]
            poses[t] = p
        assert poses and all(np.diff(list(poses)) > 0)
        reports[name]["internal"] = summarize(poses)
        for t, row in returned.items():
            if t > first and name in row:
                np.testing.assert_allclose(poses[t][:3, 3], row[name][:3, 3], atol=1e-4)
    measured = [v["observed"] for v in reports.values() if v["observed"]]
    totals = dict(
        actors=len(logged),
        entry_anchors=len(anchors),
        observed=len(measured),
        no_traffic_tick=[k for k, v in reports.items() if not v["observed"] and not v["missing"]],
        entry_windows=re.findall(r"^catk_entry .+$", logs, re.M),
        model_calls=re.findall(r"^model .+$", logs, re.M),
        responses=modes,
        catk_forecasts=forecasts,
        missing=sum(len(v["missing"]) for v in reports.values()),
        beyond_log=sum(len(v["beyond_log"]) for v in reports.values()),
        max_source_dt_us=max(v["source"]["max_dt_us"] for v in reports.values()),
        max_internal={
            k: max(v["internal"][k] for v in reports.values())
            for k in (
                "max_dt_us",
                "max_delta_xy_m",
                "max_delta_z_m",
                "max_speed_m_s",
                "max_dv_m_s",
                "max_dyaw_deg",
            )
        },
        max_observed={
            k: max(v[k] for v in measured)
            for k in ("max_dt_us", "max_speed_m_s", "max_dv_m_s", "max_dyaw_deg")
        },
        command_counts=[commands.count(i) for i in range(4)],
        first_v_error=rows[0]["v"]["rig_error"],
        max_v_error=max(r["v"]["rig_error"] for r in rows),
        max_source_dv_m_s=max(r["source"]["max_dv_m_s"] for r in reports.values()),
        velocity_median_error={
            k: float(np.median([v["v"][k] for v in rows])) for k in ("rig_error", "world_error")
        },
    )
    result = dict(summary=totals, routes=routes, dynamics=rows, traffic=reports)
    (directory / "observations.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("observations", totals, flush=True)
    print(
        "nonzero yaw", max(rows, key=lambda r: r["v"]["world_error"] - r["v"]["rig_error"]), flush=True
    )
    if (
        totals["missing"]
        or totals["max_source_dt_us"] > 100000
        or totals["max_observed"]["max_dt_us"] > DT
    ):
        raise ValueError("Missing actor timestamps")
    if totals["max_v_error"] > 1.0:
        raise ValueError("Pose / reported velocity mismatch above 1 m/s")
    if all(c == 3 for c in commands):
        raise ValueError("All commands unknown")
    return totals


if __name__ == "__main__":
    asyncio.run(audit(next(Path(sys.argv[1]).glob("rollouts/*/*/rollout.asl")).parent))
