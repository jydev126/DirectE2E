import csv
import json
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description='Independently audit merged NAVSIM v1.1 PDMS and raw proposal records')
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--expected', type=int, required=True)
parser.add_argument('--shards', type=int, default=4)
args = parser.parse_args()
root = args.root
rows = list(csv.DictReader((root / 'navtest_merged.csv').open()))
rows = [r for r in rows if r['token'] != 'average']
lookup = {r['token']: r for r in rows}
assert len(lookup) == len(rows) == args.expected
metrics = ('no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress',
           'time_to_collision_within_bound', 'comfort', 'driving_direction_compliance', 'score')
score_error = 0.0
for row in rows:
    x = {k: float(row[k]) for k in metrics}
    combined = x['no_at_fault_collisions'] * x['drivable_area_compliance'] * (
        5*x['ego_progress'] + 5*x['time_to_collision_within_bound'] + 2*x['comfort']) / 12
    score_error = max(score_error, abs(x['score'] - combined))
assert score_error < 1e-12
seen = set()
max_xy_error = max_heading_error = max_saved_pose_error = 0.0
for index in range(args.shards):
    (directory,) = list((root / f'shard_{index}').glob('navtest_shard_*'))
    schema = json.loads((directory / 'raw_head_schema.json').read_text())
    fields = {f['name']: f for f in schema['fields']}
    tokens = json.loads((directory / 'raw_head_tokens.json').read_text())
    trajectories = [json.loads(line) for line in (directory / 'trajectories_by_token.jsonl').open()]
    assert len(tokens) == len(trajectories) == schema['samples']
    with (directory / 'raw_head.npyseq').open('rb') as stream:
        for token, item in zip(tokens, trajectories, strict=True):
            assert token == item['token'] and token in lookup and token not in seen
            seen.add(token)
            raw = np.load(stream, allow_pickle=False)
            def field(name):
                spec = fields[name]
                return raw[spec['start']:spec['end']].reshape(spec['shape'])
            pose = np.asarray(item['poses'], dtype=np.float32)
            selected = int(field('selected')[0])
            assert selected == int(np.argmax(field('score')))
            xy = field('layer_2_traj')[selected]
            heading = field('layer_2_heading')[selected]
            yaw = np.arctan2(heading[:, 0], heading[:, 1])
            max_saved_pose_error = max(max_saved_pose_error, float(np.max(np.abs(field('poses') - pose))))
            max_xy_error = max(max_xy_error, float(np.max(np.abs(xy - pose[:, :2]))))
            max_heading_error = max(max_heading_error, float(np.max(np.abs(yaw - pose[:, 2]))))
        assert not stream.read(1)
assert seen == set(lookup)
assert max_saved_pose_error == 0 and max_xy_error == 0 and max_heading_error < 1e-6
result = dict(samples=len(seen), raw_records=len(seen), valid=True,
              max_score_formula_error=score_error, max_saved_pose_error=max_saved_pose_error,
              max_selected_xy_error=max_xy_error, max_selected_heading_error=max_heading_error,
              formula='NC * DAC * (5*EP + 5*TTC + 2*comfort) / 12; driving-direction weight 0')
(root / 'independent_audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
