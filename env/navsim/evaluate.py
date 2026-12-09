"""Launch official NAVSIM v1 cache/scoring CLIs and verify navtest coverage."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import yaml


def official(module, overrides):
    subprocess.run([sys.executable, "-m", f"navsim.planning.script.{module}", *overrides], check=True)


def check_cache(cache, expected):
    from navsim.common.dataloader import MetricCacheLoader

    paths = MetricCacheLoader(cache).metric_cache_paths
    missing = expected - set(paths)
    failed = [token for token in expected & set(paths)
              if not Path(paths[token]).is_file() or not Path(paths[token]).stat().st_size]
    if missing or failed:
        raise ValueError(f"Missing {len(missing)}, failed/empty {len(failed)} official metric caches")
    return dict(expected=len(expected), covered=len(expected), missing=0, failed=0,
                extra=len(set(paths)-expected), cache_path=str(cache))


def balanced_subset(split):
    """One temporal midpoint from each official log, deterministic independent of cache/model."""
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter, SensorConfig

    spec = {k: v for k, v in split.items() if not k.startswith("_")}
    loader = SceneLoader(sensor_blobs_path=None,
                         data_path=Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs/test",
                         scene_filter=SceneFilter(**spec), sensor_config=SensorConfig.build_no_sensors())
    if set(loader.tokens) != set(split["tokens"]):
        raise ValueError("Official navtest scene/token coverage mismatch")
    groups = loader.get_tokens_list_per_log()
    records = [dict(log=log, token=tokens[len(tokens)//2]) for log, tokens in sorted(groups.items())]
    if not 100 <= len(records) <= 200 or len(records) != len(split["log_names"]):
        raise ValueError("Expected 100–200 tokens and one per official log")
    return records


def verify_trajectories(path, expected_count):
    import numpy as np

    poses = np.asarray([json.loads(line) for line in path.read_text().splitlines()])
    if poses.shape != (expected_count, 8, 3) or not np.isfinite(poses).all():
        raise ValueError("Trajectory audit count, shape, or finiteness failed")
    xy = poses[..., :2]
    increments = np.diff(np.concatenate([np.zeros((len(poses), 1, 2)), xy], axis=1), axis=1)
    distances = np.linalg.norm(xy, axis=-1)
    speeds = np.linalg.norm(increments, axis=-1) / .5
    # Broad unit/scale sanity bounds, not a PDM score or driving quality threshold.
    scale_ok = bool(distances.max() <= 200 and speeds.max() <= 80)
    return dict(samples=len(poses), all_finite=True, shape=list(poses.shape), scale_ok=scale_ok,
                max_displacement_m=float(distances.max()), max_step_speed_mps=float(speeds.max()),
                mean_final_displacement_m=float(distances[:, -1].mean()),
                max_abs_heading_rad=float(np.abs(poses[..., 2]).max()),
                sanity_limits=dict(displacement_m=200, step_speed_mps=80))


def verify_raw_head(path, trajectory_path, tokens, out):
    import numpy as np

    with path.open('rb') as probe_stream:
        first_raw = np.load(probe_stream, allow_pickle=False)
    base_size = 24 + 3 * 3 * (64 * 8 * 2) + 64 + 64 + 1
    rem = int(first_raw.shape[0]) - base_size
    if rem % 64 != 0 or rem // 64 not in (5, 6):
        raise ValueError(f'Unexpected raw head record length: {first_raw.shape[0]}')
    num_quality = rem // 64
    fields = [('poses', [8, 3])]
    fields += [(f'layer_{i}_{name}', [64, 8, 2]) for i in range(3)
               for name in ('disp', 'traj', 'heading')]
    fields += [('z_safe', [64, num_quality]), ('z_im', [64]), ('score', [64]), ('selected', [1])]
    offsets, offset = [], 0
    for name, shape in fields:
        size = math.prod(shape)
        offsets.append(dict(name=name, shape=shape, start=offset, end=offset + size))
        offset += size
    with path.open('rb') as raw_stream, trajectory_path.open() as trajectory_stream:
        for token, line in zip(tokens, trajectory_stream, strict=True):
            raw = np.load(raw_stream, allow_pickle=False)
            if raw.shape != (offset,) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError(f'Invalid raw head record: {token}')
            if not np.array_equal(raw[:24].reshape(8, 3), np.asarray(json.loads(line), dtype=np.float32)):
                raise ValueError(f'Raw and scored trajectories differ: {token}')
            selected = int(raw[-1])
            if raw[-1] != selected or not 0 <= selected < 64 or selected != np.argmax(raw[-65:-1]):
                raise ValueError(f'Invalid raw proposal selection: {token}')
        if raw_stream.read(1):
            raise ValueError('Extra raw head records')
    schema = dict(format='concatenated numpy .npy records, float32, allow_pickle=False',
                  token_order='raw_head_tokens.json', fields=offsets, floats_per_record=offset,
                  samples=len(tokens))
    (out / 'raw_head_schema.json').write_text(json.dumps(schema, indent=2) + '\n')
    (out / 'raw_head_tokens.json').write_text(json.dumps(tokens) + '\n')
    return schema


def verify_results(path, expected):
    from dataclasses import fields
    from navsim.common.dataclasses import PDMResults

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    average = [r for r in rows if r["token"] == "average"]
    scenarios = [r for r in rows if r["token"] != "average"]
    if len(average) != 1 or len(scenarios) != len(expected) or {r["token"] for r in scenarios} != expected:
        raise ValueError(f"Official CSV does not cover the expected {len(expected)} unique navtest tokens")
    if any(row["valid"].lower() != "true" for row in rows):
        raise ValueError("The official scorer reported invalid scenarios")
    result = {}
    for field in fields(PDMResults):
        vals = [float(row[field.name]) for row in scenarios]
        mean = float(average[0][field.name])
        if not all(math.isfinite(v) for v in vals) or not math.isclose(mean, statistics.fmean(vals), abs_tol=1e-10):
            raise ValueError(f"Invalid score or average for {field.name}")
        result[field.name] = mean
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True, dest="action")
    cache = actions.add_parser("cache", help="Build and check the official navtest metric cache")
    score = actions.add_parser("score", help="Score trained weights and verify every row")
    for action in (cache, score):
        action.add_argument("--cache-dir", type=Path, required=True,
                            help="Parent directory for separate full/smoke caches")
        action.add_argument("--smoke-token", help="Process exactly this official navtest token")
        action.add_argument("--smoke-log", help="Log containing the requested token (optional speedup)")
    cache.add_argument("--workers", type=int, default=1, help="Official CPU process pool size")
    score.add_argument("--balanced-subset", action="store_true", help="One token per navtest log; reuse full cache")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--weights", choices=["ema", "model"], default="ema")
    score.add_argument("--device", default="cuda", help="Agent device, e.g. cuda:0")
    score.add_argument("--scoring-mode", choices=["expected_pdms", "calibrated_pdms", "legacy"], default="expected_pdms",
                       help="V2-A proposal selection formula (default: zero-fitting expected_pdms)")
    score.add_argument("--save-raw-head", action="store_true", help="Save all proposal head outputs")
    score.add_argument("--shard-count", type=int, default=1, help="Partition full navtest deterministically")
    score.add_argument("--shard-index", type=int, default=0, help="Zero-based partition index")
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/common/train_test_split"
    split = yaml.safe_load((config / "scene_filter/navtest.yaml").read_text())
    expected = set(split["tokens"])
    if not expected or len(expected) != len(split["tokens"]):
        raise ValueError("Invalid official navtest token manifest")
    overrides = ["train_test_split=navtest", "worker=sequential"]
    scope = "navtest"
    if args.smoke_token:
        if args.smoke_token not in expected:
            parser.error("--smoke-token must belong to the official navtest split")
        scope = f"smoke_{args.smoke_token}"
        expected = {args.smoke_token}
        overrides += ["train_test_split.scene_filter.tokens=" + json.dumps([args.smoke_token])]
    if args.smoke_log:
        if not args.smoke_token or args.smoke_log not in split["log_names"]:
            parser.error("--smoke-log requires a smoke token and official navtest log")
        overrides += ["train_test_split.scene_filter.log_names=" + json.dumps([args.smoke_log])]
    cache_dir = args.cache_dir.resolve() / scope
    if args.action == "cache":
        if cache_dir.exists():
            try:
                summary = check_cache(cache_dir, expected)
            except (ValueError, FileNotFoundError, AssertionError):
                pass
            else:
                print(json.dumps(dict(summary, reused=True)))
                return
        if args.workers < 1:
            parser.error("--workers must be positive")
        if args.workers > 1:
            overrides[1:] = ["worker=single_machine_thread_pool", "worker.use_process_pool=true",
                             f"worker.max_workers={args.workers}", *overrides[2:]]
        start = time.perf_counter()
        official("run_metric_caching", [*overrides, "cache.cache_path=" + json.dumps(str(cache_dir))])
        summary = check_cache(cache_dir, expected)
        summary.update(seconds=time.perf_counter()-start, workers=args.workers)
        (cache_dir / "verified.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Verified {len(expected)} metric caches in {cache_dir}")
        return

    full_cache_summary = check_cache(cache_dir, expected)
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard count or index")
    if args.shard_count != 1 and (args.smoke_token or args.balanced_subset):
        parser.error("Sharding applies only to full navtest")
    if args.balanced_subset:
        if args.smoke_token:
            parser.error("--balanced-subset cannot be combined with smoke")
        records = balanced_subset(split)
        expected = {r["token"] for r in records}
        overrides += ["train_test_split.scene_filter.tokens=" + json.dumps(sorted(expected))]
        scope = "navtest_balanced_subset"
    elif args.shard_count != 1:
        expected = set(sorted(expected)[args.shard_index::args.shard_count])
        overrides += ["train_test_split.scene_filter.tokens=" + json.dumps(sorted(expected))]
        scope = f"navtest_shard_{args.shard_index}_of_{args.shard_count}"
    checkpoint = args.checkpoint.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=scope + "_", dir=args.out.resolve()))
    if args.balanced_subset:
        (out / "tokens.json").write_text(json.dumps(records, indent=2) + "\n")
    trajectory_file = out / "trajectories.jsonl"
    start = time.perf_counter()
    official("run_pdm_score", [
        *overrides, "experiment_name=directe2e", "output_dir=" + json.dumps(str(out)),
        "metric_cache_path=" + json.dumps(str(cache_dir)),
        "agent._target_=env.navsim.agent.DirectE2EAgent",
        "+agent.checkpoint_path=" + json.dumps(str(checkpoint)), "+agent.weights=" + args.weights,
        "+agent.device=" + json.dumps(args.device),
        "+agent.scoring_mode=" + json.dumps(args.scoring_mode),
        "+agent.trajectory_audit_path=" + json.dumps(str(trajectory_file)),
        *(["+agent.raw_output_path=" + json.dumps(str(out / 'raw_head.npyseq'))] if args.save_raw_head else []),
    ])
    (result_file,) = list(out.glob("*.csv"))
    metrics = verify_results(result_file, expected)
    trajectories = verify_trajectories(trajectory_file, len(expected))
    # Sequential official scoring appends one trajectory per successful CSV row.
    # Only associate them after full validity and count verification.
    with result_file.open(newline="") as stream:
        tokens = [row["token"] for row in csv.DictReader(stream) if row["token"] != "average"]
    with trajectory_file.open() as source, (out / "trajectories_by_token.jsonl").open("w") as target:
        for token, line in zip(tokens, source, strict=True):
            target.write(json.dumps(dict(token=token, poses=json.loads(line)), allow_nan=False) + "\n")
    raw_summary = verify_raw_head(out / 'raw_head.npyseq', trajectory_file, tokens, out) if args.save_raw_head else None
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(scope=scope, samples=len(expected), metrics=metrics, weights=args.weights,
                   checkpoint=str(checkpoint), sha256=digest, csv=result_file.name,
                   valid_samples=len(expected), valid_rate=1., trajectory_audit=trajectories,
                   cache=full_cache_summary, device=args.device, scoring_mode=args.scoring_mode,
                   shard_index=args.shard_index, shard_count=args.shard_count,
                   raw_head=raw_summary,
                   seconds=time.perf_counter()-start)
    (out / "verified.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not trajectories["scale_ok"]:
        raise ValueError(f"Trajectory scale sanity failed: {trajectories}")
    print(f"Verified {len(expected)} official PDMS rows: {result_file} (score={metrics['score']:.6f})")


if __name__ == "__main__":
    main()
