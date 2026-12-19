"""Build a diverse, verified N-scene AlpaSim regression manifest from existing local archives."""

import argparse
import json
import os
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assets import HOT, OSS, sha
from .driver import command as route_command
from .scene import CACHE, export, load
from .subset import INDEX, PILOT, official


def list_part001_scenes():
    info = json.loads((INDEX / "archives.json").read_text())["part001"]
    src = OSS / info["path"]
    if not src.exists():
        raise FileNotFoundError(src)
    scenes = set()
    with tarfile.open(src, "r|gz", bufsize=4 << 20) as archive:
        for m in archive:
            parts = Path(m.name).parts
            if len(parts) >= 3 and parts[:2] == ("navtest", "assets"):
                scenes.add(parts[2])
    return sorted(scenes)


def extract_if_needed(key, scenes, existing_files=None):
    info = json.loads((INDEX / "archives.json").read_text())[key]
    src = OSS / info["path"]
    digest = info["lfs"]["oid"]
    if src.stat().st_size != info["size"]:
        raise ValueError(f"Size mismatch for {src}")
    existing_files = dict(existing_files or {})
    target = set(scenes)
    records = {}
    found = set()
    with tarfile.open(src, "r|gz", bufsize=4 << 20) as archive:
        for m in archive:
            if m.isdir():
                continue
            path = Path(m.name)
            parts = path.parts
            if not m.isfile() or path.is_absolute() or ".." in parts:
                raise ValueError(m.name)
            if key == "nuplan_test":
                if parts[0] != key:
                    raise ValueError(path)
                if parts[1] in target:
                    found.add(parts[1])
                elif parts[1] not in ("maps", "scenes_list.dill"):
                    continue
            elif key == "configs":
                if parts[:2] != ("navtest", "configs") or path.stem not in target:
                    continue
                found.add(path.stem)
            else:
                if parts[:2] != ("navtest", "assets") or parts[2] not in target:
                    continue
                found.add(parts[2])
            dest = HOT / path
            if not dest.resolve().is_relative_to(HOT.resolve()) or m.name in records:
                raise ValueError(dest)
            if dest.exists() and dest.stat().st_size == m.size:
                fp = existing_files.get(m.name, {}).get("sha256") or sha(dest)
                records[m.name] = dict(size=m.size, sha256=fp)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            stage = dest.with_suffix(dest.suffix + ".part")
            if stage.exists():
                stage.unlink()
            with stage.open("xb") as stream:
                shutil.copyfileobj(archive.extractfile(m), stream, length=4 << 20)
            fp = sha(stage)
            if stage.stat().st_size != m.size:
                raise ValueError(dest)
            stage.replace(dest)
            records[m.name] = dict(size=m.size, sha256=fp)
    missing = target - found
    if missing:
        raise ValueError(f"{key} missing {len(missing)} scenes: {sorted(missing)[:5]}")
    print(f"[extract:{key}] scenes={len(found)} files={len(records)}", flush=True)
    return dict(archive_sha256=digest, files=records)


def classify_scene(scene_id, tmp_manifest):
    data = load(scene_id, tmp_manifest)
    rig = data.rig
    pos = rig.trajectory.positions
    yaws = rig.trajectory.yaws
    # Net heading change over the 5 s clip (in degrees)
    dyaw = float(np.rad2deg(np.arctan2(np.sin(yaws[-1] - yaws[0]), np.cos(yaws[-1] - yaws[0]))))
    # Speed and path length
    v = np.linalg.norm(rig.recorded_rig_linear_velocities_in_local[:, :2], axis=-1)
    v_mean = float(np.mean(v))
    dist_m = float(np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=-1)))
    # Route heading relative to initial ego pose (rough left/straight/right proxy)
    n_actors = len(data.traffic_objects)
    n_dyn = sum(not o.is_static for o in data.traffic_objects.values())
    if dyaw >= 15.0:
        maneuver = "left"
    elif dyaw <= -15.0:
        maneuver = "right"
    elif v_mean >= 10.0:
        maneuver = "fast_straight"
    else:
        maneuver = "straight"
    log_prefix = scene_id.rsplit("-", 1)[0]
    return dict(
        scene=scene_id,
        log=log_prefix,
        location=data.scene.location,
        maneuver=maneuver,
        dyaw_deg=round(dyaw, 2),
        v_mean_m_s=round(v_mean, 2),
        dist_m=round(dist_m, 2),
        actors=n_actors,
        dynamic_actors=n_dyn,
    )


def select_diverse(profiles, target_n, must_include):
    by_id = {p["scene"]: p for p in profiles}
    chosen = []
    chosen_ids = set()
    log_counts = defaultdict(int)

    def add(sid):
        if sid in by_id and sid not in chosen_ids:
            chosen.append(by_id[sid])
            chosen_ids.add(sid)
            log_counts[by_id[sid]["log"]] += 1

    for sid in must_include:
        add(sid)

    # Prioritize turns (left/right) and fast_straight across distinct logs first
    buckets = {
        "left": [p for p in profiles if p["maneuver"] == "left"],
        "right": [p for p in profiles if p["maneuver"] == "right"],
        "fast_straight": [p for p in profiles if p["maneuver"] == "fast_straight"],
        "straight": [p for p in profiles if p["maneuver"] == "straight"],
    }
    for k in buckets:
        buckets[k].sort(key=lambda p: (-p["dynamic_actors"], -abs(p["dyaw_deg"]), p["scene"]))

    quotas = [("left", 8), ("right", 8), ("fast_straight", 7), ("straight", target_n)]
    for name, quota in quotas:
        added = 0
        # Pass 1: max 2 per log; Pass 2: relax
        for cap in (2, 5, 99):
            for p in buckets[name]:
                if len(chosen) >= target_n or added >= quota:
                    break
                if p["scene"] in chosen_ids or log_counts[p["log"]] >= cap:
                    continue
                add(p["scene"])
                added += 1
    return chosen[:target_n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--pool", type=int, default=90, help="Candidate scenes from part001 to profile")
    p.add_argument("--out", type=Path, default=INDEX / "reg30.json")
    p.add_argument("--cache-list", type=Path, default=None, help="Optional cached part001 scene list file")
    args = p.parse_args()

    valid_official = set(official())
    if args.cache_list and args.cache_list.exists():
        raw = [line.strip().split("/")[-1] for line in args.cache_list.read_text().splitlines() if line.strip()]
        avail = sorted(s for s in set(raw) if s in valid_official)
    else:
        avail = sorted(s for s in list_part001_scenes() if s in valid_official)
    print(f"Available official scenes in part001: {len(avail)}", flush=True)

    # Pick a log-spread candidate pool of size args.pool, always including pilot verified scene
    must = ["2021.05.25.14.16.10_veh-35_00083_00485-24567f5ad57455c4"]
    by_log = defaultdict(list)
    for s in avail:
        by_log[s.rsplit("-", 1)[0]].append(s)
    pool = []
    seen = set()
    for s in must:
        if s in avail and s not in seen:
            pool.append(s)
            seen.add(s)
    idx = 0
    logs = sorted(by_log)
    while len(pool) < min(args.pool, len(avail)):
        progressed = False
        for lg in logs:
            if idx < len(by_log[lg]):
                s = by_log[lg][idx]
                if s not in seen:
                    pool.append(s)
                    seen.add(s)
                    progressed = True
                    if len(pool) >= args.pool:
                        break
        if not progressed:
            break
        idx += 1

    pilot_data = json.loads(PILOT.read_text()) if PILOT.exists() else {}
    cfg_entry = extract_if_needed("configs", pool, pilot_data.get("configs", {}).get("files"))
    nuplan_entry = extract_if_needed("nuplan_test", pool, pilot_data.get("nuplan_test", {}).get("files"))

    tmp_manifest = args.out.with_suffix(".pool.tmp")
    tmp_manifest.write_text(
        json.dumps(dict(scenes=pool, configs=cfg_entry, nuplan_test=nuplan_entry))
    )
    profiles = []
    for s in pool:
        try:
            profiles.append(classify_scene(s, tmp_manifest))
        except Exception as exc:
            print(f"[skip] {s}: {exc}", flush=True)
    tmp_manifest.unlink(missing_ok=True)

    chosen = select_diverse(profiles, args.count, must)
    scenes = [c["scene"] for c in chosen]
    print(
        "Selected maneuvers:",
        {m: sum(1 for c in chosen if c["maneuver"] == m) for m in ("left", "right", "fast_straight", "straight")},
        "unique_logs:",
        len({c["log"] for c in chosen}),
        flush=True,
    )

    # Filter configs & nuplan_test entries to selected scenes, then extract MTGS assets from part001
    cfg_final = extract_if_needed("configs", scenes, cfg_entry["files"])
    nuplan_final = extract_if_needed("nuplan_test", scenes, nuplan_entry["files"])
    part1_final = extract_if_needed("part001", scenes, pilot_data.get("part001", {}).get("files"))

    manifest_obj = dict(
        scenes=scenes,
        profiles=chosen,
        configs=cfg_final,
        nuplan_test=nuplan_final,
        part001=part1_final,
    )
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest_obj, indent=2) + "\n")
    tmp.replace(args.out)
    print(f"Wrote {args.out} ({len(scenes)} scenes, sha={sha(args.out)[:12]})", flush=True)

    # Export CAT-K .pt caches for any missing scenes
    for i, s in enumerate(scenes, 1):
        pt = CACHE / (s + ".pt")
        if pt.exists():
            continue
        print(f"[catk-export {i}/{len(scenes)}] {s}", flush=True)
        # export() uses PILOT by default; call CATKSceneAdapter via scene.load(s, args.out)
        import torch
        from alpasim_trafficsim.catk.scene_adapter import CATKSceneAdapter

        data = load(s, args.out)
        env = CATKSceneAdapter(map_polyline_length_k=4).load(data)
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp_pt = pt.with_suffix(".tmp")
        torch.save(env, tmp_pt)
        tmp_pt.replace(pt)
    print("All CAT-K caches ready.", flush=True)


if __name__ == "__main__":
    main()
