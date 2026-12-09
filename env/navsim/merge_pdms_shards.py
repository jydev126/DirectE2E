"""Merge verified sequential official NAVSIM scoring shards without losing raw rows."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

import yaml

from env.navsim.evaluate import verify_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--shards', type=int, required=True)
    args = parser.parse_args()
    split_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    tokens = sorted(yaml.safe_load(split_path.read_text())['tokens'])
    if len(tokens) != len(set(tokens)):
        raise ValueError('Duplicate split tokens')
    all_rows, all_trajectories, summaries = [], [], []
    for index in range(args.shards):
        matches = list((args.root / f'shard_{index}').glob(f'navtest_shard_{index}_of_{args.shards}_*/verified.json'))
        if len(matches) != 1:
            raise ValueError(f'Shard {index} expected one verified result, got {len(matches)}')
        summary = json.loads(matches[0].read_text())
        expected = set(tokens[index::args.shards])
        if summary['shard_index'] != index or summary['shard_count'] != args.shards:
            raise ValueError('Shard identity mismatch')
        if not summary.get('raw_head') or summary['raw_head']['samples'] != len(expected):
            raise ValueError('Raw proposal head output missing or incomplete')
        result = matches[0].parent / summary['csv']
        verify_results(result, expected)
        with result.open(newline='') as stream:
            rows = [row for row in csv.DictReader(stream) if row['token'] != 'average']
        trajectories = [json.loads(line) for line in (matches[0].parent / 'trajectories_by_token.jsonl').read_text().splitlines()]
        if [row['token'] for row in rows] != [item['token'] for item in trajectories]:
            raise ValueError('Trajectory/score token order differs')
        all_rows.extend(rows)
        all_trajectories.extend(trajectories)
        summaries.append(summary)
    if len({s['sha256'] for s in summaries}) != 1 or len({s['weights'] for s in summaries}) != 1:
        raise ValueError('Checkpoint identity or weights differ')
    if len(all_rows) != len(tokens) or {r['token'] for r in all_rows} != set(tokens):
        raise ValueError('Combined coverage mismatch')
    all_rows.sort(key=lambda row: row['token'])
    all_trajectories.sort(key=lambda row: row['token'])
    fields = list(all_rows[0])
    metric_fields = [field for field in fields if field not in ('', 'Unnamed: 0', 'token', 'valid')]
    averages = {field: statistics.fmean(float(row[field]) for row in all_rows) for field in metric_fields}
    if not all(math.isfinite(value) for value in averages.values()):
        raise ValueError('Nonfinite combined metric')
    output_fields = [field for field in fields if field not in ('', 'Unnamed: 0')]
    result_path = args.root / 'navtest_merged.csv'
    with result_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=output_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
        writer.writerow(dict(token='average', valid='True', **averages))
    verified = verify_results(result_path, set(tokens))
    with (args.root / 'trajectories_by_token.jsonl').open('w') as stream:
        for item in all_trajectories:
            stream.write(json.dumps(item, allow_nan=False) + '\n')
    result = dict(scope='navtest', samples=len(tokens), valid_samples=len(tokens), metrics=verified,
                  weights=summaries[0]['weights'], checkpoint=summaries[0]['checkpoint'],
                  sha256=summaries[0]['sha256'], shards=args.shards,
                  csv=result_path.name, trajectories='trajectories_by_token.jsonl',
                  raw_head='See each shard: raw_head.npyseq, raw_head_tokens.json, raw_head_schema.json')
    (args.root / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
