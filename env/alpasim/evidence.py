"""Compare local plans against *executed* GT-free controller states, never estimates."""

import json
from pathlib import Path

import cv2
import numpy as np
from alpasim_utils.logs import async_read_pb_log

from .observations import audit
from .driver import CAMERAS, DT, planar, pose


def motion(origin, target):
    relative = np.linalg.inv(planar(origin)) @ planar(target)
    return np.array([relative[0, 3], relative[1, 3], np.arctan2(relative[1, 0], relative[0, 0])])


def errors(plans, starts, executed):
    rows = []
    for t, plan in sorted(plans.items()):
        offsets = []
        for k, expected in enumerate(plan, 1):
            end = t + k * DT
            if end > max(executed):
                break
            actual = motion(starts[t], executed[end])
            delta = actual - expected
            delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            offsets.append(
                dict(
                    dt_s=0.5 * k,
                    executed=actual.tolist(),
                    error=delta.tolist(),
                    distance_m=float(np.linalg.norm(delta[:2])),
                )
            )
        if not offsets:
            raise ValueError(f"Missing executed point for {t}")
        rows.append(dict(time_us=t, plan=plan.tolist(), horizons=offsets))
    return rows


async def extract(out, unbound, result, *, fixture=False):
    directory = Path(unbound.save_path_root) / str(unbound.rollout_uuid)
    checks = await audit(directory)
    first = unbound.closed_loop_start_us
    asl = str(directory / "rollout.asl")
    records = [
        json.loads(row) for row in next((out / "driver").glob("*.jsonl")).read_text().splitlines()
    ]
    plans = {r["now_us"]: np.array(r["plan"]) for r in records}
    if list(plans) != list(range(first, unbound.end_timestamp_us, DT)):
        raise ValueError("Policy timestamps do not match scored intervals")
    stats = [json.loads(row) for row in (out / "backend/sqp.jsonl").read_text().splitlines()]
    scored = [r for r in stats if r["t"] >= first]
    if [r["t"] for r in scored] != list(plans) or not all(r["solves"] for r in scored):
        raise ValueError("Missing SQP solves")
    starts, executed, accel = {}, {}, {}
    async for entry in async_read_pb_log(asl, raise_on_malformed=True):
        if entry.HasField("controller_request") and entry.controller_request.state.timestamp_us >= first:
            q = entry.controller_request
            starts[q.state.timestamp_us] = pose(q.state.pose)
        if entry.HasField("controller_return"):
            for state in entry.controller_return.states:
                t = state.timestamp_us
                if t <= first:
                    continue
                executed[t] = pose(state.pose_local_to_rig)
                a = state.dynamic_state.linear_acceleration
                accel[t] = [a.x, a.y]
    rows = errors(plans, starts, executed)
    with (directory / "tracking.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    times = sorted(accel)
    a = np.array([accel[t] for t in times])
    jerk = np.diff(a, axis=0) / (np.diff(times)[:, None] / 1e6)
    dist = [r["horizons"][0]["distance_m"] for r in rows]
    metrics = dict(
        camera_source="CPU_TEST_PATTERN" if fixture else "MTGS",
        scene=unbound.scene_id,
        scored_steps=len(rows),
        command_counts=checks["command_counts"],
        duration_s=(unbound.end_timestamp_us - first) / 1e6,
        tracking_by_horizon={
            str(h / 2): dict(n=len(values), mean_m=float(np.mean(values)), max_m=max(values))
            for h in range(1, 9)
            if (
                values := [
                    row["horizons"][h - 1]["distance_m"] for row in rows if len(row["horizons"]) >= h
                ]
            )
        },
        mean_tracking_m=float(np.mean(dist)),
        max_tracking_m=max(dist),
        sqp_failures=sum(r["failures"] for r in scored),
        sqp_solves=sum(r["solves"] for r in scored),
        accel_xy_rms_m_s2=np.sqrt(np.mean(a * a, axis=0)).tolist(),
        jerk_xy_rms_m_s3=np.sqrt(np.mean(jerk * jerk, axis=0)).tolist(),
    )
    failed = {r["t"] for r in scored if r["failures"]}
    for m in result.timestep_metrics:
        if m.name not in (
            "collision_any",
            "collision_at_fault",
            "offroad",
            "progress",
            "progress_rel",
            "progress_rel_to_total",
        ):
            continue
        valid = [
            (int(t), float(v))
            for t, v, ok in zip(m.timestamps_us, m.values, m.valid, strict=True)
            if ok and t > first
        ]
        if valid:
            if m.name.startswith("progress"):
                metrics[m.name + "_last"] = valid[-1][1]
            else:
                metrics[m.name] = max(v for _, v in valid)
                failed.update(min(plans, key=lambda s: abs(s - t)) for t, v in valid if v)
    if not {"collision_any", "offroad"} <= metrics.keys() or "progress_last" not in metrics:
        raise ValueError(f"Incomplete metrics {metrics}")
    deviation = {
        t: float(np.linalg.norm((unbound.gt_ego_trajectory.interpolate_pose(t).vec3[:2] - p[:2, 3])))
        for t, p in starts.items()
    }
    peak = max(deviation, key=deviation.get)
    metrics["log_deviation_m"] = deviation
    metrics["max_log_deviation_us"] = peak
    selected = failed | {
        first,
        rows[len(rows) // 2]["time_us"],
        peak,
        rows[int(np.argmax(dist))]["time_us"],
    }
    metrics["frames_us"] = sorted(selected)
    await export_frames(directory, selected, fixture)
    (directory / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(metrics)
    return directory


async def export_frames(directory, selected, fixture):
    asl = str(directory / "rollout.asl")
    raw = directory / "camera"
    raw.mkdir(exist_ok=True)
    frames = {t: {} for t in selected}
    async for entry in async_read_pb_log(asl, raise_on_malformed=True):
        if entry.HasField("driver_camera_image"):
            cam = entry.driver_camera_image.camera_image
            if cam.frame_end_us in frames:
                if cam.logical_id not in CAMERAS or cam.logical_id in frames[cam.frame_end_us]:
                    raise ValueError("Unknown or duplicate camera")
                if not fixture:
                    if not cam.image_bytes.startswith(b"\xff\xd8"):
                        raise ValueError("Expected a JPEG from MTGS")
                    (raw / f"{cam.frame_end_us}-{cam.logical_id}.jpg").write_bytes(cam.image_bytes)
                img = cv2.imdecode(np.frombuffer(cam.image_bytes, np.uint8), 1)
                tile = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, cam.logical_id, (12, 24), 0, 0.65, (0, 235, 255), 2)
                frames[cam.frame_end_us][cam.logical_id] = cv2.copyMakeBorder(
                    tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(16, 16, 16)
                )
    prefix = "test-pattern" if fixture else "mtgs"
    for t, row in frames.items():
        grid = np.vstack([np.hstack([row[c] for c in group]) for group in (CAMERAS[:4], CAMERAS[4:])])
        if not cv2.imwrite(str(directory / f"{prefix}-{t}.jpg"), grid):
            raise OSError(directory)


if __name__ == "__main__":
    import asyncio
    import sys

    run = Path(sys.argv[1])
    (asl,) = run.glob("rollouts/*/*/rollout.asl")
    summary = json.loads((asl.parent / "summary.json").read_text())
    if summary["camera_source"] != "MTGS":
        raise ValueError("Real MTGS episode required")
    asyncio.run(export_frames(asl.parent, summary["frames_us"], False))
    print("ASL native images exported", summary["frames_us"])
