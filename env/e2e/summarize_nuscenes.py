"""Audit sharded inference outputs and recompute validation summaries from saved raw arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--tokens', type=Path, required=True)
p.add_argument('--available-horizons', action='store_true', help='Summarize whole-second horizons only when the future is available')
a = p.parse_args()
tokens = json.loads(a.tokens.read_text())
metas = [json.loads((a.out / f'rank{i}.json').read_text()) for i in range(4)]
assert len({m['checkpoint_sha256'] for m in metas}) == len({m['config_sha256'] for m in metas}) == 1
files = [np.load(a.out / f'rank{i}.npz', allow_pickle=False) for i in range(4)]
d = {k: np.concatenate([f[k] for f in files]) for k in files[0].files}
order = np.argsort(d['index'])
d = {k: v[order] for k, v in d.items()}
assert len(tokens) == 6019 and np.array_equal(d['index'], np.arange(len(tokens)))
assert d['token'].tolist() == tokens
for k,v in d.items():
    if np.issubdtype(v.dtype, np.number):
        assert np.isfinite(v).all(), k
selected = d['selected'].astype(int)
assert np.array_equal(selected, np.argmax(d['score'], axis=1))
xy = d['layer2_traj'][np.arange(len(tokens)), selected]
assert np.allclose(xy, d['poses'][..., :2], atol=1e-6, rtol=0)
valid = d['valid'].astype(bool)
complete = valid.all(axis=1)
err = np.linalg.norm(d['poses'][..., :2].astype(np.float64) - d['target'][..., :2], axis=-1)
e = err[complete]
proposals = d['layer2_traj'][complete].astype(np.float64)
gt = d['target'][complete, None, :, :2]
minade = np.linalg.norm(proposals - gt, axis=-1).mean(axis=-1).min(axis=-1).mean()
def dist(x):
    delta = np.diff(x.astype(np.float64), axis=1, prepend=np.zeros_like(x[:, :1]))
    return (np.linalg.norm(delta, axis=-1) * valid).sum()
maskdac = complete & d['dac_valid'].astype(bool)
maskddc = complete & d['ddc_valid'].astype(bool)
metrics = dict(total_samples=len(tokens), complete_samples=int(complete.sum()), l2_1s=float(e[:,:2].mean()), l2_2s=float(e[:,:4].mean()), l2_3s=float(e[:,:6].mean()), avg_l2=float(np.mean([e[:,:2].mean(),e[:,:4].mean(),e[:,:6].mean()])), minade_3s=float(minade), collision_rate=float((~d['nc'][complete].astype(bool)).mean()), dac_rate=float(d['dac'][maskdac].mean()), ddc_rate=float(d['ddc'][maskddc].mean()), progress_ratio=float(dist(d['poses'][...,:2])/dist(d['target'][...,:2])), checkpoint_sha256=metas[0]['checkpoint_sha256'], config_sha256=metas[0]['config_sha256'], note='Collision, DAC and DDC use this model training validation geometry; raw trajectories and three decoder layers are retained in rank NPZ files.')
assert metrics['complete_samples'] == 5119
(a.out/'summary.json').write_text(json.dumps(metrics, indent=2)+'\n')
print(json.dumps(metrics, indent=2))
if a.available_horizons:
    records = [json.loads(line) for i in range(4) for line in (a.out / f'native_available_rank{i}.jsonl').open()]
    records.sort(key=lambda r: r['index'])
    prefix = np.cumprod(valid, axis=1).sum(axis=1)
    expected = np.flatnonzero(prefix >= 2)
    assert [r['index'] for r in records] == expected.tolist()
    assert [r['token'] for r in records] == d['token'][expected].tolist()
    result = {'protocol': 'BEV-Planner native footprint; each 1/2/3s horizon uses only frames with a complete horizon',
              'total_samples': len(tokens), 'scored_samples': len(records),
              'excluded_under_1s': int((prefix < 2).sum()), 'horizons': {}}
    for h in (1, 2, 3):
        eligible = [r for r in records if f'L2_{h}' in r]
        assert len(eligible) == int((prefix >= 2*h).sum())
        rec = {'samples': len(eligible)}
        for key in ('L2', 'CR', 'CCR'):
            rec[key] = float(np.mean([r[f'{key}_{h}'] for r in eligible]))
        assert abs(rec['L2'] - float(err[prefix >= 2*h, :2*h].mean())) < 1e-5
        result['horizons'][f'{h}s'] = rec
    for key in ('L2', 'CR', 'CCR'):
        result[f'mean_horizon_{key}'] = float(np.mean([result['horizons'][f'{h}s'][key] for h in (1,2,3)]))
    full = [r for r in records if f'L2_3' in r]
    result['complete_3s_only'] = {'samples': len(full)}
    for key in ('L2', 'CR', 'CCR'):
        result['complete_3s_only'][f'mean_horizon_{key}'] = float(np.mean([r[f'{key}_{h}'] for r in full for h in (1,2,3)]))
    (a.out/'native_available_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
if all((a.out / f'native_rank{i}.jsonl').exists() for i in range(4)):
    records = [json.loads(line) for i in range(4) for line in (a.out / f'native_rank{i}.jsonl').open()]
    records.sort(key=lambda r: r['index'])
    expected = np.flatnonzero(complete)
    assert [r['index'] for r in records] == expected.tolist()
    assert [r['token'] for r in records] == d['token'][complete].tolist()
    native = {'complete_samples': len(records), 'protocol': 'BEV-Planner native footprint CR/CCR; percentage averaged across 1s, 2s, 3s horizons'}
    for key in ('L2', 'CR', 'CCR'):
        for h in (1,2,3):
            native[f'{key}_{h}s'] = float(np.mean([r[f'{key}_{h}'] for r in records]))
        native[key] = float(np.mean([native[f'{key}_{h}s'] for h in (1,2,3)]))
    assert abs(native['L2'] - metrics['avg_l2']) < 1e-5
    (a.out / 'native_summary.json').write_text(json.dumps(native, indent=2)+'\n')
    print(json.dumps(native, indent=2))
