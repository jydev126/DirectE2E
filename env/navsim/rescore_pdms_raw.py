"""Rescore saved V2-A 64-proposal raw outputs using the official NAVSIM PDM scorer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
import lzma
import os
from pathlib import Path
import pickle
import statistics
import time

import numpy as np
import torch
import yaml

from env.navsim.evaluate import check_cache, verify_results, verify_trajectories
from mmdet3d.models.fbbev.planner_head.navsim_mmp_head import SCORING_MODES, score_proposals


def _score_one(item):
    token, cache_file, poses = item
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    with lzma.open(cache_file, 'rb') as stream:
        metric_cache = pickle.load(stream)
    sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.1)
    result = pdm_score(
        metric_cache=metric_cache,
        model_trajectory=Trajectory(poses=poses),
        future_sampling=sampling,
        simulator=PDMSimulator(sampling),
        scorer=PDMScorer(sampling, PDMScorerConfig()),
    )
    row = asdict(result)
    row['token'] = token
    row['valid'] = 'True'
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True, help='Root containing shard_0..shard_{k-1} raw head outputs')
    parser.add_argument('--cache-dir', type=Path, required=True, help='Official navtest metric cache directory')
    parser.add_argument('--scoring-mode', choices=SCORING_MODES, default='calibrated_pdms')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    split_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    expected_tokens = sorted(yaml.safe_load(split_path.read_text())['tokens'])
    expected_set = set(expected_tokens)
    cache_summary = check_cache(args.cache_dir.resolve(), expected_set)

    from navsim.common.dataloader import MetricCacheLoader
    cache_paths = MetricCacheLoader(args.cache_dir.resolve()).metric_cache_paths

    source_verified = json.loads((args.raw_root / 'verified.json').read_text())
    selected_records = []
    seen = set()
    for shard_idx in range(args.shards):
        (shard_dir,) = list((args.raw_root / f'shard_{shard_idx}').glob(f'navtest_shard_{shard_idx}_of_{args.shards}_*'))
        schema = json.loads((shard_dir / 'raw_head_schema.json').read_text())
        fields = {f['name']: f for f in schema['fields']}
        tokens = json.loads((shard_dir / 'raw_head_tokens.json').read_text())
        with (shard_dir / 'raw_head.npyseq').open('rb') as stream:
            for token in tokens:
                raw = np.load(stream, allow_pickle=False)
                if token in seen or token not in expected_set:
                    raise ValueError(f'Unexpected or duplicate token in raw shard: {token}')
                seen.add(token)

                def field(name):
                    spec = fields[name]
                    return raw[spec['start']:spec['end']].reshape(spec['shape'])

                z_safe = torch.from_numpy(field('z_safe'))[None]
                z_im = torch.from_numpy(field('z_im'))[None]
                disp = torch.from_numpy(field('layer_2_disp'))[None]
                scores = score_proposals(z_safe, z_im, disp, mode=args.scoring_mode)[0]
                if not torch.isfinite(scores).all():
                    raise ValueError(f'Nonfinite rescored proposal score: {token}')
                chosen = int(scores.argmax().item())
                xy = field('layer_2_traj')[chosen]
                hdg = field('layer_2_heading')[chosen]
                yaw = np.arctan2(hdg[:, 0], hdg[:, 1])[:, None]
                poses = np.concatenate([xy, yaw], axis=-1).astype(np.float32)
                selected_records.append((token, str(cache_paths[token]), poses, chosen))
            if stream.read(1):
                raise ValueError(f'Extra raw records in shard {shard_idx}')

    if seen != expected_set:
        raise ValueError(f'Raw shard token coverage mismatch: {len(seen)} vs {len(expected_set)}')
    selected_records.sort(key=lambda item: item[0])

    start = time.perf_counter()
    work_items = [(tok, cpath, poses) for tok, cpath, poses, _ in selected_records]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_score_one, work_items, chunksize=32))
    elapsed = time.perf_counter() - start

    args.out.mkdir(parents=True, exist_ok=True)
    metric_fields = [
        'no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress',
        'time_to_collision_within_bound', 'comfort', 'driving_direction_compliance', 'score',
    ]
    averages = {field: statistics.fmean(float(row[field]) for row in rows) for field in metric_fields}
    csv_path = args.out / f'navtest_{args.scoring_mode}.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['token', 'valid', *metric_fields])
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(token='average', valid='True', **averages))

    traj_raw_path = args.out / 'trajectories.jsonl'
    traj_tok_path = args.out / 'trajectories_by_token.jsonl'
    with traj_raw_path.open('w') as raw_out, traj_tok_path.open('w') as tok_out:
        for token, _, poses, chosen in selected_records:
            poses_list = poses.tolist()
            raw_out.write(json.dumps(poses_list, allow_nan=False) + '\n')
            tok_out.write(json.dumps(dict(token=token, selected=chosen, poses=poses_list), allow_nan=False) + '\n')

    metrics = verify_results(csv_path, expected_set)
    trajectories = verify_trajectories(traj_raw_path, len(expected_set))
    if not trajectories['scale_ok']:
        raise ValueError(f'Trajectory scale sanity failed: {trajectories}')

    summary = dict(
        scope='navtest',
        samples=len(expected_set),
        valid_samples=len(expected_set),
        valid_rate=1.0,
        scoring_mode=args.scoring_mode,
        metrics=metrics,
        weights=source_verified['weights'],
        checkpoint=source_verified['checkpoint'],
        sha256=source_verified['sha256'],
        source_raw_root=str(args.raw_root),
        csv=csv_path.name,
        trajectories=traj_tok_path.name,
        trajectory_audit=trajectories,
        cache=cache_summary,
        workers=args.workers,
        seconds=elapsed,
    )
    (args.out / 'verified.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
