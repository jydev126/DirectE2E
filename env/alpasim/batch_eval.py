"""Multi-GPU parallel AlpaSim closed-loop batch evaluator with per-GPU shared policy workers."""

import argparse
import asyncio
import csv
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _worker_main(args):
    from .driver import constant_speed, make_transform
    from .policy import PolicyWorker
    from .rollout import rollout

    logging.basicConfig(level=logging.WARNING)
    manifest = Path(args.manifest)
    scenes = json.loads(manifest.read_text())["scenes"]
    my_scenes = [s for i, s in enumerate(scenes) if i % args.num_shards == args.shard_id]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    record_file = out_root / f"shard_{args.shard_id}.jsonl"
    done_scenes = set()
    if args.resume:
        for p in out_root.glob("shard_*.jsonl"):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done_scenes.add(rec["scene"])
    my_scenes = [s for s in my_scenes if s not in done_scenes]
    if not my_scenes:
        print(f"[GPU shard {args.shard_id}] all assigned scenes already done.", flush=True)
        return

    policy = constant_speed
    transform = make_transform(None)
    if args.policy == "custom":
        policy = PolicyWorker(args.config, args.ckpt, use_ema=not args.no_ema)
        transform = make_transform(policy.cfg)
    elif args.policy == "v4":
        from .v4 import V4

        policy = V4()

    try:
        for idx, scene in enumerate(my_scenes, 1):
            scene_dir = out_root / "episodes" / scene
            if scene_dir.exists():
                import shutil

                shutil.rmtree(scene_dir)
            t0 = time.time()
            try:
                res_dir = asyncio.run(
                    rollout(
                        scene,
                        manifest,
                        scene_dir,
                        args.policy,
                        config_path=args.config,
                        ckpt_path=args.ckpt,
                        use_ema=not args.no_ema,
                        allow_missing_assets=True,
                        shared_policy=policy,
                        shared_transform=transform,
                    )
                )
                summary = json.loads((Path(res_dir) / "summary.json").read_text())
                row = dict(
                    scene=scene,
                    status="ok",
                    elapsed_s=round(time.time() - t0, 2),
                    rollout_dir=str(res_dir),
                    summary=summary,
                )
            except Exception as exc:
                row = dict(scene=scene, status="error", elapsed_s=round(time.time() - t0, 2), error=repr(exc))
            with record_file.open("a") as f:
                f.write(json.dumps(row, allow_nan=True) + "\n")
            print(
                f"[GPU shard {args.shard_id} | {idx}/{len(my_scenes)}] {scene[-16:]} "
                f"status={row['status']} ({row['elapsed_s']}s)",
                flush=True,
            )
    finally:
        if hasattr(policy, "close"):
            policy.close()


def _read_parquet_metrics(episode_dir: Path) -> dict:
    try:
        import polars as pl

        pq = next(episode_dir.glob("rollouts/*/*/metrics.parquet"), None)
        if pq is None:
            return {}
        df = pl.read_parquet(pq)
        out = {}
        for name, val in zip(df["name"].to_list(), df["values"].to_list()):
            if name in ("wrong_lane", "left_corridor_laterally", "dist_to_gt_location"):
                out[name] = float(val) if val is not None else None
            elif name.startswith("min_ade@"):
                out[name] = float(val) if val is not None else None
        return out
    except Exception:
        return {}


def _aggregate(out_root: Path, manifest: Path):
    scenes = json.loads(manifest.read_text())["scenes"]
    rows = []
    for p in sorted(out_root.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    by_scene = {r["scene"]: r for r in rows}

    csv_rows = []
    ok_rows = []
    for scene in scenes:
        r = by_scene.get(scene, dict(scene=scene, status="missing"))
        if r["status"] != "ok":
            csv_rows.append(dict(scene=scene, status=r["status"], error=r.get("error", "")))
            continue
        s = r["summary"]
        pq = _read_parquet_metrics(out_root / "episodes" / scene)
        acc = s.get("accel_xy_rms_m_s2") or [None, None]
        cmds = s.get("command_counts") or [0, 0, 0, 0]
        item = dict(
            scene=scene,
            status="ok",
            collision_any=s.get("collision_any"),
            offroad=s.get("offroad"),
            wrong_lane=pq.get("wrong_lane"),
            progress=s.get("progress_last"),
            progress_rel=s.get("progress_rel_last"),
            min_ade_05s=pq.get("min_ade@0.5s(gt)"),
            min_ade_10s=pq.get("min_ade@1.0s(gt)"),
            min_ade_25s=pq.get("min_ade@2.5s(gt)"),
            track_05_mean_m=s.get("mean_tracking_m"),
            sqp_failed=s.get("sqp_failures"),
            lon_acc_rms=acc[0],
            lat_acc_rms=acc[1],
            cmd_l=cmds[0],
            cmd_s=cmds[1],
            cmd_r=cmds[2],
            elapsed_s=r["elapsed_s"],
        )
        csv_rows.append(item)
        ok_rows.append(item)

    def mean_of(key):
        vals = [float(x[key]) for x in ok_rows if x.get(key) is not None and np.isfinite(float(x[key]))]
        return float(np.mean(vals)) if vals else None

    agg = dict(
        total_scenes=len(scenes),
        ok_scenes=len(ok_rows),
        failed_scenes=len(scenes) - len(ok_rows),
        collision_rate=mean_of("collision_any"),
        offroad_rate=mean_of("offroad"),
        wrong_lane_rate=mean_of("wrong_lane"),
        progress_mean=mean_of("progress"),
        progress_rel_mean=mean_of("progress_rel"),
        min_ade_05s_mean=mean_of("min_ade_05s"),
        min_ade_10s_mean=mean_of("min_ade_10s"),
        min_ade_25s_mean=mean_of("min_ade_25s"),
        track_05_mean_m=mean_of("track_05_mean_m"),
        sqp_failed_total=sum(int(x["sqp_failed"] or 0) for x in ok_rows),
        lon_acc_rms_mean=mean_of("lon_acc_rms"),
        lat_acc_rms_mean=mean_of("lat_acc_rms"),
        command_totals=dict(
            left=sum(int(x["cmd_l"]) for x in ok_rows),
            straight=sum(int(x["cmd_s"]) for x in ok_rows),
            right=sum(int(x["cmd_r"]) for x in ok_rows),
        ),
    )
    (out_root / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")
    keys = list(csv_rows[0].keys()) if csv_rows else ["scene", "status"]
    with (out_root / "per_scene.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)
    print("\n=== AGGREGATE ===", json.dumps(agg, indent=2), flush=True)
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policy", choices=["dummy", "v4", "custom"], default="custom")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--shard-id", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=None)
    args = p.parse_args()

    if args.shard_id is not None:
        _worker_main(args)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for i, gpu in enumerate(gpus):
        env = dict(os.environ, ALPASIM_GPU=gpu, GIT_HASH=os.environ.get("GIT_HASH", "unknown"))
        cmd = [
            "bash",
            "env/alpasim.sh",
            "python",
            "-u",
            "-m",
            "env.alpasim.batch_eval",
            "--manifest",
            str(args.manifest),
            "--out-dir",
            str(args.out_dir),
            "--policy",
            args.policy,
            "--shard-id",
            str(i),
            "--num-shards",
            str(len(gpus)),
        ]
        if args.config:
            cmd += ["--config", str(args.config)]
        if args.ckpt:
            cmd += ["--ckpt", str(args.ckpt)]
        if args.no_ema:
            cmd += ["--no-ema"]
        if args.resume:
            cmd += ["--resume"]
        log_f = (args.out_dir / f"shard_{i}_gpu{gpu}.log").open("w")
        procs.append((gpu, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
        print(f"Launched shard {i} on GPU {gpu}", flush=True)

    rc = 0
    for gpu, proc, log_f in procs:
        code = proc.wait()
        log_f.close()
        print(f"Shard GPU {gpu} exited with code {code}", flush=True)
        rc |= code
    _aggregate(args.out_dir, args.manifest)
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
