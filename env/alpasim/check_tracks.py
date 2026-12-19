"""Audit native traffic snapshots. ASL interpolation is only for offline log comparisons."""

import argparse
import ast
import asyncio
import json
import os
import re
import sys
from math import dist, hypot, isclose, isfinite
from pathlib import Path


def inspect(run):
    (observations,) = run.glob("rollouts/*/*/observations.json")
    audit = json.loads(observations.read_text())
    summary = audit["summary"]
    snapshots = [json.loads(s) for s in (run / "backend/tracks.jsonl").read_text().splitlines()]
    ticks = [s["t"] for s in snapshots]
    if ticks != [row[0] for row in summary["responses"]] or summary["missing"]:
        raise ValueError("Traffic timestamps disagree with ASL")
    peaks = {}
    for snap in snapshots:
        if set(snap["tracks"]) != set(audit["traffic"]):
            raise ValueError("Actor list differs from ASL")
        for actor, track in snap["tracks"].items():
            t = track["t"]
            points = track["xyz"]
            for stamp, xyz, yaw in zip(t, points, track["yaw"], strict=True):
                if len(xyz) != 3 or not all(map(isfinite, [stamp, *xyz, yaw])):
                    raise ValueError((actor, stamp, "invalid pose"))
            dt = [b - a for a, b in zip(t, t[1:])]
            if any(d <= 0 or d > 100000 for d in dt):
                raise ValueError((actor, t, "time gap or duplicate"))
            v = [
                tuple((b[k] - a[k]) * 1e6 / d for k in range(2))
                for a, b, d in zip(points, points[1:], dt)
            ]
            if snap is not snapshots[-1] or len(v) < 2:
                continue
            peak, i = max((dist(a, b), i) for i, (a, b) in enumerate(zip(v, v[1:])))
            peaks[actor] = dict(
                dv_m_s=peak,
                t_us=t[i : i + 3],
                xy_m=[p[:2] for p in points[i : i + 3]],
                speed_m_s=[hypot(*a) for a in v[max(i - 1, 0) : i + 2]],
                speed_t_us=t[max(i - 1, 0) : i + 3],
            )
    actor = max(peaks, key=lambda k: peaks[k]["dv_m_s"])
    if not isclose(peaks[actor]["dv_m_s"], summary["max_internal"]["max_dv_m_s"], abs_tol=1e-6):
        raise ValueError("Maximum velocity change disagrees with observations")
    return dict(
        run=str(run),
        snapshots_checked=len(ticks),
        actors=len(audit["traffic"]),
        missing=summary["missing"],
        finite=True,
        responses=summary["responses"],
        peak_actor=actor,
        peak=peaks[actor],
        per_actor_with_two_intervals=peaks,
    )


def peak_change(points):
    times = sorted(points)
    if len(times) < 3:
        return None
    velocities = [
        tuple((points[b][k] - points[a][k]) * 1e6 / (b - a) for k in (0, 1))
        for a, b in zip(times, times[1:])
    ]
    dv, i = max((dist(a, b), i) for i, (a, b) in enumerate(zip(velocities, velocities[1:])))
    return dict(dv_m_s=dv, stamps=times[i : i + 3], speeds=[hypot(*v) for v in velocities[i : i + 2]])


def logged_xy(raw, stamp):
    """Offline reference only, never extrapolate beyond a recorded track."""
    if stamp in raw:
        return raw[stamp]
    left = max(t for t in raw if t < stamp)
    right = min(t for t in raw if t > stamp)
    fraction = (stamp - left) / (right - left)
    return tuple(a + (b - a) * fraction for a, b in zip(raw[left], raw[right]))


def check_model_xy(events, tracks, source, release):
    """Compare committed speeds with the unmerged CAT-K output and exact source samples."""
    reference = {k: {} for k in tracks}
    for event in events:
        now = event["t"]
        for k in event["predicted"]:
            anchor = event["released"].get(k, event["calls"][0]["anchor"])
            (call,) = [c for c in event["calls"] if c["anchor"] == anchor]
            xy = call["model_xy"][k]
            if len(xy) != 6 or any(not all(map(isfinite, p)) for p in xy):
                raise ValueError(("Missing or invalid CAT-K output", k, anchor))
            knots = {anchor + i * 100000: p for i, p in enumerate(xy)}
            # Verify the prediction starts at the previous committed endpoint.
            seq = tracks[k]
            if dist(seq["xyz"][seq["t"].index(anchor)][:2], xy[0]) > 1e-5:
                raise ValueError(("Changed CAT-K input anchor", k, anchor))
            committed = {t: p for t, p in knots.items() if anchor < t < now}
            committed[now] = logged_xy(knots, now)
            if reference[k].keys() & committed.keys():
                raise ValueError(("Duplicate CAT-K commit", k, anchor))
            reference[k].update(committed)
    xy_errors, velocity_errors, delta_errors, stops, starts = [], [], [], [], []
    for k, seq in tracks.items():
        t = seq["t"]
        xy = [p[:2] for p in seq["xyz"]]
        cutoff = release.get(k, t[-1])
        ref = [logged_xy(source[k], s) if s <= cutoff else reference[k][s] for s in t]
        xy_errors.extend(dist(p, q) for p, q in zip(xy, ref, strict=True))

        def diff(a, b, scale):
            return [(y - x) * scale for x, y in zip(a, b, strict=True)]

        def velocities(pts):
            return [diff(a, b, 1e6 / (j - i)) for a, b, i, j in zip(pts, pts[1:], t, t[1:])]

        v, original = velocities(xy), velocities(ref)
        for i, (a, b) in enumerate(zip(v, original, strict=True)):
            if t[i + 1] <= cutoff:
                continue
            velocity_errors.append(dist(a, b))
            delta_errors.append(dist(diff(v[i - 1], a, 1), diff(original[i - 1], b, 1)))
            if hypot(*v[i - 1]) > 0 and hypot(*a) == 0:
                stops.append([k, t[i], hypot(*v[i - 1])])
            if hypot(*v[i - 1]) == 0 and hypot(*a) > 0:
                starts.append([k, t[i], hypot(*a)])
    if max(xy_errors) > 1e-5:
        raise ValueError("Trajectory differs from observation or official CAT-K output")
    return dict(
        checked_xy=len(xy_errors),
        forecast_intervals=len(velocity_errors),
        max_xy_error_m=max(xy_errors),
        max_v_error_m_s=max(velocity_errors),
        max_dv_error_m_s=max(delta_errors),
        moving_to_zero=stops,
        zero_to_moving=starts,
    )


def phased_handover(run, audit, source, first, holds, records):
    """Independently derive phase membership from ASL, cross-check every committed prefix."""
    backend = run / "backend"
    events = [json.loads(s) for s in (backend / "handover.jsonl").read_text().splitlines()]
    snapshots = [json.loads(s) for s in (backend / "tracks.jsonl").read_text().splitlines()]
    (observations,) = run.glob("rollouts/*/*/observations.json")
    replies = json.loads(observations.read_text())["traffic"]
    ticks = [t for t, _, mode in audit["responses"] if mode == "catk"]
    if [e["t"] for e in events] != ticks or ticks != [s["t"] for s in snapshots if s["t"] > first]:
        raise ValueError("Missing post-warmup CAT-K call")
    native = {
        k: sorted(t for t in row if t <= ticks[-1] and t % 100000 == 0) for k, row in source.items()
    }
    short = sorted(k for k, ts in native.items() if len(ts) < 5)
    release = {
        k: max(first, ts[4]) for k, ts in native.items() if len(ts) >= 5 and max(source[k]) >= first
    }
    failures, init, model = [], 0, 0
    calls = {}
    previous = first
    for e in events:
        now = e["t"]
        predicted = {k for k, t in release.items() if t < now}
        pending = {k for k, row in source.items() if min(row) <= now <= max(row)} - predicted
        returned = {k for k, item in replies.items() if str(now) in item["xyz"]}
        new = {k: t for k, t in release.items() if previous <= t < now}
        if (
            sorted(predicted) != e["predicted"]
            or sorted(pending) != sorted(e["initializing"])
            or returned != predicted | pending
            or new != e["released"]
            or sorted(e["short_track_unhanded"]) != short
        ):
            raise ValueError(("Actor phase mismatch", now, new, pending, e))
        if [c["anchor"] for c in e["calls"]] != sorted({previous, *new.values()}):
            raise ValueError("Handover windows do not match fifth observations")
        for call in e["calls"]:
            t = call["anchor"]
            counts = call["history"]
            if counts.keys() != {k for k, stamp in release.items() if stamp <= t}:
                raise ValueError(("Active model inputs", t))
            if min(counts.values()) < 5 or any(
                counts[k] != 5 for k in counts if t == release[k] > first
            ):
                raise ValueError(("Unexpected history", t, counts))
            calls[t] = len(counts)
        init += len(pending)
        model += len(predicted)
        previous = now
    logged_calls = {
        int(a): int(n) for a, n in re.findall(r"^model (\d+) steps 5 active (\d+) ", records, re.M)
    }
    if (
        calls != logged_calls
        or len(calls) != len(re.findall(r"^model ", records, re.M))
        or holds.keys() != calls.keys()
    ):
        raise ValueError("Missing model/hold record")
    if any(holds.values()):
        failures.append("sparse_history_hold")
    tracks = snapshots[-1]["tracks"]
    for snap in snapshots:
        for k, seq in snap["tracks"].items():
            for col in ("t", "xyz", "yaw"):
                if tracks[k][col][: len(seq[col])] != seq[col]:
                    raise ValueError(("Committed history changed", snap["t"], k, col))
    changes = {phase: [] for phase in ("warmup", "initializing", "handover", "predicted")}
    per_actor, reanchors = {}, {}
    for k, seq in tracks.items():
        ts = seq["t"]
        data = dict(zip(ts, (p[:2] for p in seq["xyz"]), strict=True))
        anchor = release.get(k, ticks[-1])
        raw = source[k]
        if not {t for t in native[k] if t <= anchor} <= data.keys():
            raise ValueError(("Missing observation", k))
        for t, xy in data.items():
            if t <= anchor and dist(logged_xy(raw, t), xy) > 1e-5:
                raise ValueError(("Initialization differs from ASL", k, t))
        if k in release:
            # Native knots after handover can be forecast timestamps as well.
            # Require the exact forecast grid, including any sub-step at the RPC.
            grid = []
            prev = anchor
            for t in ticks:
                if t > prev:
                    grid.extend(range(prev + 100000, t, 100000))
                    grid.append(t)
                    prev = t
            if anchor not in data or [t for t in ts if t > anchor] != grid:
                raise ValueError(("Non-forecast timestamp after handover", k, grid, ts))
            shared = [t for t in grid if t in raw and dist(raw[t], data[t]) < 1e-5]
            if shared:
                reanchors[k] = shared
        for a, b, c in zip(ts, ts[1:], ts[2:]):
            phase = (
                "warmup"
                if c <= first
                else "initializing"
                if c <= anchor
                else "handover"
                if b == anchor
                else "predicted"
            )
            change = dict(actor=k, **peak_change({t: data[t] for t in (a, b, c)}))
            changes[phase].append(change)
            if phase == "handover":
                per_actor[k] = change
    reference_check = None
    if any("model_xy" in call for e in events for call in e["calls"]):
        reference_check = check_model_xy(events, tracks, source, release)
    if reanchors:
        failures.append("coincident_post_handover_logged_poses")
    if per_actor.keys() != release.keys():
        raise ValueError("Missing handover velocity samples")
    return dict(
        run=str(run),
        actors=len(source),
        handover_us=first,
        responses=audit["responses"],
        missing=audit["missing"],
        finite=audit["finite"],
        prediction_failures=failures,
        short_track_unhanded=short,
        ended_before_global=sorted(k for k, row in source.items() if max(row) < first),
        release_us=release,
        initializing_actor_ticks=init,
        predicted_actor_ticks=model,
        model_active_counts=calls,
        reanchored_on_logged_poses=len(reanchors),
        coincident_points=reanchors,
        sparse_history_hold=sum(map(len, holds.values())),
        reference_check=reference_check,
        handover_velocity=per_actor,
        peak_by_phase={
            p: max(rows, key=lambda r: r["dv_m_s"], default=None) for p, rows in changes.items()
        },
        intervals_by_phase={p: len(rows) for p, rows in changes.items()},
    )


async def handover(run):
    """Read-only audit of the current adapter. No resampling or simulated counterfactuals."""
    from alpasim_utils.logs import async_read_pb_log

    if os.environ["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("CPU only")
    (asl,) = run.glob("rollouts/*/*/rollout.asl")
    source = {}
    async for e in async_read_pb_log(str(asl), raise_on_malformed=True):
        if e.HasField("traffic_session_request"):
            session = e.traffic_session_request
            first = session.handover_time_us
            for obj in session.logged_object_trajectories:
                if obj.object_id != "EGO":
                    source[obj.object_id] = {
                        p.timestamp_us: (p.pose.vec.x, p.pose.vec.y) for p in obj.trajectory.poses
                    }
    audit = inspect(run)
    backend = run / "backend"
    tracks = json.loads((backend / "tracks.jsonl").read_text().splitlines()[-1])["tracks"]
    if tracks.keys() != source.keys():
        raise ValueError("ASL actor set differs from history")
    records = (backend / "services.log").read_text()
    holds = {}
    for stamp, count, actors in re.findall(
        r"^model (\d+) .* sparse_history_hold (\d+) held_actors (\[.*\])$", records, re.M
    ):
        keys = set(ast.literal_eval(actors))
        if int(count) != len(keys) or not keys <= source.keys():
            raise ValueError("Inconsistent hold mask")
        holds[int(stamp)] = sorted(keys)
    if (backend / "handover.jsonl").is_file():
        return phased_handover(run, audit, source, first, holds, records)
    events = re.findall(r"^catk_entry (\d+) (\d+) (\[.*?\])(?: handover (\[.*?\]))?$", records, re.M)
    starts, reanchors = {}, {}
    for query, anchor, new, released in events:
        for group, actors in ((starts, new), (reanchors, released)):
            for key in ast.literal_eval(actors or "[]"):
                if key in group or int(anchor) >= int(query):
                    raise ValueError("Invalid actor handover")
                group[key] = int(anchor), int(query)
    warmup, entries, shared = {}, {}, {}
    for key, track in tracks.items():
        data = dict(zip(track["t"], [p[:2] for p in track["xyz"]], strict=True))
        raw = source[key]
        prior = {t: p for t, p in data.items() if t < first}
        if any(t not in raw or dist(raw[t], p) > 1e-5 for t, p in prior.items()):
            raise ValueError(f"Warmup differs from ASL for {key}")
        if change := peak_change(prior):
            warmup[key] = change
        cutoff = starts[key][1] if key in starts else first
        matched = [t for t in data.keys() & raw.keys() if t > cutoff and dist(raw[t], data[t]) < 1e-5]
        if matched:
            shared[key] = sorted(matched)
        if key not in starts:
            continue
        anchor, query = starts[key]
        observed = sorted(t for t in raw if t <= anchor)
        if not observed or observed[-1] != anchor or dist(raw[anchor], data[anchor]) > 1e-5:
            raise ValueError(f"Missing original entry point for {key}")
        # The incoming response may be force-static even on a CAT-K step.
        # Check its displacement, then locate any later reintroduction of
        # recorded samples through the adapter's fifth-observation branch.
        restored = []
        if key in reanchors:
            fifth, release = reanchors[key]
            if fifth != sorted(raw)[4] or not query < fifth < release:
                raise ValueError(f"Unexpected re-anchor for {key}")
            restored = [t for t in raw if query < t <= fifth]
            if any(t not in data or dist(raw[t], data[t]) > 1e-5 for t in restored):
                raise ValueError(f"History does not match the source for {key}")
        if holds and (key in holds[anchor]) != (len(observed) < 5):
            raise ValueError(f"History and sparse hold mask disagree for {key}")
        window = None
        end = query + 500_000
        if end in data and end <= max(raw):
            window = dict(
                interval_us=[query, end],
                internal_m=dist(data[query], data[end]),
                source_m=dist(logged_xy(raw, query), logged_xy(raw, end)),
            )
        entries[key] = dict(
            anchor_us=anchor,
            query_us=query,
            source_points=len(observed),
            first_prediction_held=key in holds[anchor] if holds else None,
            next_half_second=window,
            anchor_to_query_speed=dist(data[anchor], data[query]) * 1e6 / (query - anchor),
            reanchor_and_query_us=reanchors.get(key),
            restored_source_us=restored,
            source_peak=peak_change(raw),
            internal_peak=peak_change(data),
            source_has_16_points=len(raw) >= 16,
        )
    peak = max(warmup, key=lambda k: warmup[k]["dv_m_s"], default=None)
    failures = []
    if reanchors:
        failures.append("reanchored_on_logged_poses")
    if any(holds.values()):
        failures.append("sparse_history_hold")
    if any(t > first and mode != "catk" for t, _, mode in audit["responses"]):
        failures.append("non_catk_response")
    if len(holds) != len(re.findall(r"^model ", records, re.M)) or not holds:
        failures.append("incomplete_hold_audit")
    return dict(
        run=str(run),
        actors=len(source),
        handover_us=first,
        responses=audit["responses"],
        prediction_failures=failures,
        held_actors_by_model_anchor_us=holds,
        post_query_coincident_source_points=shared,
        warmup_peak_actor=peak,
        warmup_peak=warmup.get(peak),
        new_actors=len(entries),
        under_five=sum(v["source_points"] < 5 for v in entries.values()),
        reanchored_after_entry=sum(bool(v["restored_source_us"]) for v in entries.values()),
        restored_points=sum(len(v["restored_source_us"]) for v in entries.values()),
        too_short_for_16=sum(not v["source_has_16_points"] for v in entries.values()),
        entries=entries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--handover", action="store_true")
    parser.add_argument("runs", nargs="+", type=Path)
    options = parser.parse_args()
    failed = False
    for folder in options.runs:
        result = asyncio.run(handover(folder)) if options.handover else inspect(folder)
        print(json.dumps(result, allow_nan=False))
        failed |= bool(result.get("prediction_failures"))
    sys.exit(1 if failed else 0)
