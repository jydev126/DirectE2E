"""Trace dynamic actors from TrafficReturn into every MTGS request, without replaying physics."""

import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from alpasim_utils.logs import async_read_pb_log

from .assets import HOT, sha
from .driver import CAMERAS, DT, pose
from .subset import PILOT


def source_history(scene):
    files = json.loads(PILOT.read_text())["nuplan_test"]["files"]
    result = {}
    for hz in (10, 20):
        key = f"nuplan_test/{scene}/agent_data_dt{1 / hz:.2f}.feather"
        path = HOT / key
        if sha(path) != files[key]["sha256"]:
            raise ValueError(key)
        result[hz] = {
            key: np.sort(group.scene_ts.to_numpy(dtype=np.int64)) * (1000000 // hz)
            for key, group in pd.read_feather(path).groupby("agent_id")
        }
    return result


async def check(run):
    meta = yaml.safe_load((run / "run_metadata.yaml").read_text())
    (asl,) = run.glob("rollouts/*/*/rollout.asl")
    history = source_history(meta["scene"])
    expected, rendered, anchors = {}, {}, {}
    first = query = None
    async for e in async_read_pb_log(str(asl), raise_on_malformed=True):
        if e.HasField("traffic_session_request"):
            session = e.traffic_session_request
            first = session.handover_time_us
            static = {o.object_id for o in session.logged_object_trajectories if o.is_static}
        if e.HasField("traffic_request"):
            query = e.traffic_request.time_query_us
        if e.HasField("traffic_return") and query > first:
            if query in expected:
                raise ValueError("Duplicate response")
            expected[query] = {}
            anchors[query] = {}
            for u in e.traffic_return.object_trajectory_updates:
                if u.object_id in static:
                    continue
                (pt,) = [p for p in u.trajectory.poses if p.timestamp_us == query]
                if u.object_id in expected[query]:
                    raise ValueError("Duplicate actor")
                expected[query][u.object_id] = pose(pt.pose)
                if len(u.trajectory.poses) > 1:
                    anchor, endpoint = u.trajectory.poses
                    if endpoint.timestamp_us != query or anchor.timestamp_us >= query:
                        raise ValueError("Unexpected traffic history")
                    anchors[query][u.object_id] = (anchor.timestamp_us, pose(anchor.pose))
        if e.HasField("aggregated_render_request"):
            for q in e.aggregated_render_request.rgb_requests:
                t = q.frame_end_us
                if t <= first:
                    continue
                key = q.camera_intrinsics.logical_id
                group = rendered.setdefault(t, {})
                if key in group or q.scene_id != meta["scene"]:
                    raise ValueError("Duplicate camera or unexpected scene")
                group[key] = q
    if (
        not expected
        or expected.keys() != rendered.keys()
        or list(expected) != list(range(first + DT, max(expected) + 1, DT))
    ):
        raise ValueError("Incomplete post-handover coverage")
    rows, errors, start_errors = [], [], []
    total = missing = extra = 0
    for t, targets in expected.items():
        group = rendered[t]
        if set(group) != set(CAMERAS):
            raise ValueError("Missing cameras")
        req = group["CAM_F0"]
        if any(
            q.dynamic_objects != req.dynamic_objects or q.frame_start_us != req.frame_start_us
            for q in group.values()
        ):
            raise ValueError("Inconsistent dynamic objects across cameras")
        actual = {o.track_id: pose(o.pose_pair.end_pose) for o in req.dynamic_objects}
        if len(actual) != len(req.dynamic_objects):
            raise ValueError("Duplicate actor in render request")
        for obj in req.dynamic_objects:
            if obj.track_id in anchors[t]:
                stamp, ref = anchors[t][obj.track_id]
                if stamp != req.frame_start_us:
                    raise ValueError("Entry anchor is not the exposure start")
                start_errors.append(float(abs(ref - pose(obj.pose_pair.start_pose)).max()))
        gaps = {}
        for actor in sorted(targets.keys() - actual.keys()):
            gaps[actor] = {
                f"{hz}Hz": dict(
                    first_us=int(source[actor][0]),
                    samples_before_query=int((source[actor] < t).sum()),
                    covers_open=bool(source[actor][0] <= req.frame_start_us <= source[actor][-1]),
                )
                for hz, source in history.items()
            }
        errors.extend(float(abs(targets[k] - actual[k]).max()) for k in targets.keys() & actual.keys())
        extras = sorted(actual.keys() - targets.keys())
        rows.append(
            dict(
                start_us=req.frame_start_us,
                end_us=t,
                expected=len(targets),
                delivered=len(actual),
                entry_anchors=sorted(anchors[t]),
                gaps=gaps,
                extras=extras,
            )
        )
        total += len(targets)
        missing += len(gaps)
        extra += len(extras)
    delta = max(errors, default=None)
    return dict(
        run=str(run),
        asl_sha256=sha(asl),
        cameras=meta["cameras"],
        steps=len(rows),
        camera_requests=sum(map(len, rendered.values())),
        expected_dynamic_actor_ticks=total,
        missing=missing,
        extra=extra,
        max_end_matrix_error=delta,
        checked_anchors=len(start_errors),
        max_anchor_matrix_error=max(start_errors, default=None),
        passed=not missing and not extra and delta is not None and max([delta, *start_errors]) < 1e-5,
        rows=rows,
    )


if __name__ == "__main__":
    if os.environ["CUDA_VISIBLE_DEVICES"] or not sys.argv[1:]:
        raise ValueError("Specify one or more rollout roots, CPU only")
    reports = [asyncio.run(check(Path(f))) for f in sys.argv[1:]]
    print(json.dumps(reports, indent=2, allow_nan=False))
    sys.exit(0 if all(r["passed"] for r in reports) else 1)
