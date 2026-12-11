"""CPU, label-based paired diagnosis of two saved nuScenes proposal sets; no fitting.

All metrics use complete futures. Counterfactual quality replacement uses future GT
and is an offline diagnosis, never a deployable selection policy.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry, lane_direction_compliance
from mmdet3d.models.fbbev.planner_head.nuscenes_e2e_losses import quality_targets


METRICS = ['NC', 'DAC', 'TTC', 'EP', 'Comfort', 'DDC']
BINARY = [0, 1, 2, 4, 5]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def load_run(path):
    keys = ('index', 'token', 'poses', 'target', 'valid', 'layer2_traj', 'layer2_heading',
            'z_safe', 'z_im', 'score', 'selected', 'nc', 'dac', 'dac_valid', 'ddc', 'ddc_valid')
    files = [np.load(path / f'rank{i}.npz', allow_pickle=False) for i in range(4)]
    d = {k: np.concatenate([f[k] for f in files]) for k in keys}
    order = np.argsort(d['index'])
    d = {k: v[order] for k, v in d.items()}
    assert len(np.unique(d['index'])) == len(d['index']) == len(np.unique(d['token']))
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fiu')
    meta = [json.loads((path / f'rank{i}.json').read_text()) for i in range(4)]
    assert len({m['checkpoint_sha256'] for m in meta}) == 1
    assert len({m['config_sha256'] for m in meta}) == 1
    assert all(m['epoch'] == 12 and m['step'] == 8964 for m in meta)
    return d, meta[0]


def log_softmax(x):
    x = x.astype(np.float64) - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def score_parts(q, log_im):
    return np.stack((np.log(q[..., 0] + 1e-6), np.log(q[..., 1] + 1e-6),
                     np.log((5*q[..., 3] + 5*q[..., 2] + 2*q[..., 4])/12 + 1e-6),
                     np.log(q[..., 5] + 1e-6), .01*log_im,
                     .2*np.minimum(log_im + 4, 0)), -1)


def selected(a, idx):
    return a[np.arange(len(idx)), idx]


def evaluate_candidates(d, vc, infos, batch_size):
    arrays = {k: np.load(vc / f'{k}.npy', mmap_mode='r') for k in
              ('future_boxes', 'future_valid', 'sdf', 'lane_dir', 'has_valid_map')}
    traj = d['layer2_traj']
    n = len(traj)
    gt = d['target'][..., :2]
    err = np.linalg.norm(traj.astype(np.float64) - gt[:, None].astype(np.float64), axis=-1)
    ade = err.mean(-1)
    l2 = (err[..., :2].mean(-1) + err[..., :4].mean(-1) + ade)/3
    yaw = np.arctan2(d['layer2_heading'][..., 0], d['layer2_heading'][..., 1])
    q = 1/(1 + np.exp(-np.clip(d['z_safe'].astype(np.float64), -60, 60)))
    log_im = log_softmax(d['z_im'])
    parts = score_parts(q, log_im)
    scores = parts.sum(-1)
    assert np.max(np.abs(scores - d['score'])) < 2e-5
    assert np.array_equal(scores.argmax(-1), d['selected'])
    assert np.max(np.abs(selected(traj, d['selected']) - d['poses'][..., :2])) < 1e-6
    target, masks, clearances, sdfs = [], [], [], []
    begin = time.time()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            ids = d['index'][start:end]
            labels = {k: torch.from_numpy(np.array(v[ids])) for k, v in arrays.items()}
            path = torch.from_numpy(traj[start:end].copy())
            valid = torch.ones(end-start, 6, dtype=torch.bool)
            heading = torch.from_numpy(yaw[start:end].copy())
            ego = np.stack([np.nan_to_num(infos[int(i)]['gt_ego_lcf_feat'][:4], nan=0., posinf=0., neginf=0.) for i in ids]).astype(np.float32)
            geo = safety_geometry(path, valid, labels['future_boxes'], labels['future_valid'], labels['sdf'],
                                  labels['has_valid_map'], exempt_stopped=False, path_heading=heading)
            ddc = lane_direction_compliance(path, valid, labels['lane_dir'], labels['has_valid_map'])
            t, m = quality_targets(path, torch.from_numpy(gt[start:end].copy()), valid, labels,
                                   torch.from_numpy(ego), path_heading=heading, include_ddc=True,
                                   geo=geo, ddc_out=ddc)
            target.append(t.numpy()); masks.append(m.numpy().astype(bool))
            clearances.append(geo['min_clearance'].numpy()); sdfs.append(geo['min_sdf'].numpy())
            if start == 0 or end == n or (start // batch_size) % 50 == 0:
                print(f'geometry {end}/{n}, {time.time()-begin:.1f}s', flush=True)
    truth = np.concatenate(target)
    mask = np.concatenate(masks)
    for k, dim in [('nc', 0), ('dac', 1), ('ddc', 5)]:
        actual = selected(truth[..., dim], d['selected']).astype(bool)
        assert np.array_equal(actual, d[k].astype(bool)), (k, int((actual != d[k].astype(bool)).sum()))
    for k, dim in [('dac_valid', 1), ('ddc_valid', 5)]:
        assert np.array_equal(selected(mask[..., dim], d['selected']), d[k].astype(bool)), k
    length = np.linalg.norm(np.diff(traj, axis=2, prepend=np.zeros_like(traj[:, :, :1])), axis=-1).sum(-1)
    gt_length = np.linalg.norm(np.diff(gt, axis=1, prepend=np.zeros_like(gt[:, :1])), axis=-1).sum(-1)
    return dict(index=d['index'], token=d['token'], truth=truth, mask=mask, q=q, log_im=log_im,
                score_parts=parts, ade=ade, l2=l2, length=length, gt_length=gt_length,
                selected=d['selected'], oracle=ade.argmin(-1), oracle_l2=l2.argmin(-1),
                min_clearance=np.concatenate(clearances), min_sdf=np.concatenate(sdfs))


def summarize_choice(t, idx):
    truth, mask = selected(t['truth'], idx), selected(t['mask'], idx)
    length = selected(t['length'], idx)
    result = dict(avg_l2=float(selected(t['l2'], idx).mean()), ade3=float(selected(t['ade'], idx).mean()),
                  distance_ratio=float(length.sum()/t['gt_length'].sum()))
    for dim, name in enumerate(METRICS):
        good = mask[:, dim]
        result[name] = float(truth[good, dim].mean()) if good.any() else None
        result[name + '_n'] = int(good.sum())
    stopped = t['gt_length'] < .5
    result['stopped_n'] = int(stopped.sum())
    if stopped.any():
        result['stopped_mean_length'] = float(length[stopped].mean())
        result['stopped_l2'] = float(selected(t['l2'], idx)[stopped].mean())
        result['stopped_creep_over_1m'] = float((length[stopped] > 1).mean())
    return result


def run_diagnostics(t):
    truth, mask = t['truth'], t['mask']
    idx = t['selected']
    actual = selected(truth, idx)
    actual_mask = selected(mask, idx)
    bad = (truth[..., BINARY] < .5) & mask[..., BINARY]
    core_safe = (truth[..., 0] > .5) & mask[..., 0] & (truth[..., 1] > .5) & mask[..., 1]
    # Inapplicable DDC is neutral, but unknown road coverage cannot count as safe.
    all_safe = core_safe & ~bad.any(-1)
    safe_oracle = np.where(all_safe, t['ade'], np.inf).argmin(-1)
    has_safe = all_safe.any(-1)
    safe_oracle = np.where(has_safe, safe_oracle, idx)
    # Require all selected constraints to be observed for the alternative too;
    # require the alternative itself to have verified full road coverage.
    comparable = ((~actual_mask[:, None]) | mask).all(-1) & mask[..., 1] & actual_mask[:, None, 1]
    # DDC targets are neutral 1 when inapplicable. Do not let an alternative with
    # a newly applicable DDC violation dominate an inapplicable selected path.
    nonworse = (truth >= actual[:, None] - 1e-6).all(-1) & comparable
    nonworse &= t['ade'] <= selected(t['ade'], idx)[:, None] + 1e-9
    dominated_alt = np.where(nonworse, t['l2'], np.inf).argmin(-1)
    dominated_alt = np.where(nonworse.any(-1), dominated_alt, idx)
    improvement = selected(t['ade'], idx) - selected(t['ade'], dominated_alt)
    l2_improvement = selected(t['l2'], idx) - selected(t['l2'], dominated_alt)
    choices = {'production': idx, 'nearest_expert': t['oracle'], 'pure_imitation': t['log_im'].argmax(-1),
               'safe_nearest_expert': safe_oracle, 'nonworse_quality_nearest': dominated_alt}
    q_oracle = np.where(mask, truth, t['q'])
    choices['oracle_quality_keep_imitation'] = score_parts(q_oracle, t['log_im']).sum(-1).argmax(-1)
    for dim, name in enumerate(METRICS):
        q_cf = t['q'].copy()
        q_cf[..., dim] = q_oracle[..., dim]
        choices['oracle_' + name] = score_parts(q_cf, t['log_im']).sum(-1).argmax(-1)
    diagnostics = {name: summarize_choice(t, chosen) for name, chosen in choices.items()}
    diagnostics['selection_dominance'] = dict(
        margin_definition='Same or better all six quality targets with comparable masks and valid road coverage; no worse ADE and lower average L2.',
        over_0_1m_frames=int((l2_improvement > .1).sum()), over_0_5m_frames=int((l2_improvement > .5).sum()),
        over_0_1m_fraction=float((l2_improvement > .1).mean()), ade_over_0_1m_frames=int((improvement > .1).sum()),
        oracle_unsafe_core_fraction=float((~selected(core_safe, t['oracle'])).mean()),
        frames_with_all_binary_safe_candidate=int(has_safe.sum()))
    calibration = {}
    for dim, name in enumerate(METRICS):
        keep = mask[..., dim]
        y, p = truth[..., dim][keep], t['q'][..., dim][keep]
        skeep = actual_mask[:, dim]
        sy, sp = actual[skeep, dim], selected(t['q'], idx)[skeep, dim]
        calibration[name] = {'all_candidate_brier': float(np.mean((y-p)**2)),
                             'selected_brier': float(np.mean((sy-sp)**2)),
                             'selected_predicted_mean': float(sp.mean()), 'selected_actual_mean': float(sy.mean())}
    diagnostics['calibration'] = calibration
    t['dominated_alt'] = dominated_alt
    t['dominated_ade_gain'] = improvement
    t['dominated_l2_gain'] = l2_improvement
    t['safe_oracle'] = safe_oracle
    return diagnostics, choices


def paired_analysis(a, b, scene_ids):
    ay, by = selected(a['truth'], a['selected']), selected(b['truth'], b['selected'])
    am, bm = selected(a['mask'], a['selected']), selected(b['mask'], b['selected'])
    common = am & bm
    improved = (by > ay + 1e-6) & common
    worsened = (by < ay - 1e-6) & common
    stable_masks = (am == bm).all(-1)
    core_improved = improved[:, [0, 1]].any(-1)
    binary_improved = improved[:, BINARY].any(-1)
    binary_worsened = worsened[:, BINARY].any(-1)
    category = np.full(len(ay), 'no_binary_safety_gain', dtype='<U40')
    category[improved[:, 3] & ~binary_improved & ~binary_worsened] = 'EP_gain_only'
    category[binary_worsened & ~binary_improved] = 'binary_safety_worse'
    category[binary_improved & binary_worsened] = 'mixed_safety_tradeoff'
    category[binary_improved & ~binary_worsened] = 'TTC_Comfort_DDC_gain_only'
    category[core_improved & ~binary_worsened] = 'NC_DAC_gain_without_binary_regression'
    category[~stable_masks] = 'different_validity_masks'
    delta = selected(b['l2'], b['selected']) - selected(a['l2'], a['selected'])
    groups = {}
    for name in np.unique(category):
        m = category == name
        groups[name] = dict(frames=int(m.sum()), l2_worse_frames=int((m & (delta > .1)).sum()),
                            delta_l2_mean=float(delta[m].mean()), net_delta_l2_contribution=float(delta[m].sum()/len(delta)),
                            positive_delta_l2_share=float(delta[m].clip(0).sum()/delta.clip(0).sum()))
    slices = {}
    for name, m in [('stopped_lt_0_5m', a['gt_length'] < .5), ('moving_ge_0_5m', a['gt_length'] >= .5)]:
        slices[name] = dict(frames=int(m.sum()), v3_l2=float(selected(a['l2'], a['selected'])[m].mean()),
                            gtrs_l2=float(selected(b['l2'], b['selected'])[m].mean()),
                            net_delta_l2_contribution=float(delta[m].sum()/len(delta))) if m.any() else {'frames': 0}
    # Scene bootstrap preserves within-scene dependence; descriptive, one trained seed.
    unique = np.unique(scene_ids)
    counts = np.array([(scene_ids == sid).sum() for sid in unique])
    sums = np.array([delta[scene_ids == sid].sum() for sid in unique])
    coll_delta = ay[:, 0] - by[:, 0]
    colls = np.array([coll_delta[scene_ids == sid].sum() for sid in unique])
    rng = np.random.default_rng(0)
    draws = rng.integers(len(unique), size=(2000, len(unique)))
    den = counts[draws].sum(-1)
    ci = np.quantile(sums[draws].sum(-1)/den, [.025, .975])
    cci = np.quantile(colls[draws].sum(-1)/den, [.025, .975])
    pairs = {name: {'v3_fail_gtrs_pass': int((common[:, d] & (ay[:, d] < .5) & (by[:, d] >= .5)).sum()),
                    'v3_pass_gtrs_fail': int((common[:, d] & (ay[:, d] >= .5) & (by[:, d] < .5)).sum())}
             for d, name in enumerate(METRICS) if d in BINARY}
    return dict(mean_delta_l2=float(delta.mean()), groups=groups, motion_slices=slices, binary_transitions=pairs,
                scene_count=len(unique), delta_l2_scene_bootstrap_95ci=ci.tolist(),
                delta_collision_scene_bootstrap_95ci=cci.tolist()), category, delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v3', type=Path, required=True)
    p.add_argument('--gtrs', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(args.v3), load_run(args.gtrs)]
    common = np.intersect1d(runs[0][0]['index'], runs[1][0]['index'])
    if not args.preflight:
        assert len(common) == 6019 and all(len(r[0]['index']) == 6019 for r in runs)
    ds = [{k: v[np.searchsorted(d['index'], common)] for k, v in d.items()} for d, _ in runs]
    assert np.array_equal(ds[0]['token'], ds[1]['token'])
    assert np.array_equal(ds[0]['valid'], ds[1]['valid'])
    assert np.array_equal(ds[0]['target'], ds[1]['target'])
    complete = ds[0]['valid'].all(-1)
    ds = [{k: v[complete] for k, v in d.items()} for d in ds]
    if not args.preflight:
        assert len(ds[0]['index']) == 5119
    vc = args.cache / 'val'
    tokens = json.loads((vc / 'tokens.json').read_text())
    assert all(tokens[int(i)] == token for i, token in zip(ds[0]['index'], ds[0]['token']))
    infos = IndexedSerializedInfos(str(args.data_root / 'bev-next-nuscenes_infos_val.pkl'))
    scene_ids = np.cumsum(np.asarray(infos.starts, dtype=bool))[ds[0]['index']]
    identity = dict(sources={str(path / f'rank{i}.{ext}'): digest(path / f'rank{i}.{ext}')
                             for path in (args.v3, args.gtrs) for i in range(4) for ext in ('json', 'npz')},
                    labels={str(vc / name): digest(vc / name) for name in
                            ('tokens.json', 'future_boxes.npy', 'future_valid.npy', 'sdf.npy', 'lane_dir.npy', 'has_valid_map.npy')},
                    code={str(Path(__file__)): digest(__file__),
                          'mmp_geometry.py': digest(Path('mmdet3d/models/fbbev/planner_head/mmp_geometry.py')),
                          'nuscenes_e2e_losses.py': digest(Path('mmdet3d/models/fbbev/planner_head/nuscenes_e2e_losses.py'))})
    tables, summaries, choices = [], {}, {}
    for name, d in zip(('v3', 'gtrs'), ds):
        table_path = args.out / f'{name}_all64.npz'
        identity_path = args.out / f'{name}_identity.json'
        if table_path.exists():
            assert json.loads(identity_path.read_text()) == identity, 'Refusing stale geometry cache'
            with np.load(table_path, allow_pickle=False) as data:
                table = {k: data[k] for k in data.files}
        else:
            print(name, 'start', flush=True)
            table = evaluate_candidates(d, vc, infos, args.batch_size)
            np.savez_compressed(table_path, **table)
            write_json(identity_path, identity)
        summaries[name], choices[name] = run_diagnostics(table)
        tables.append(table)
    paired, category, delta = paired_analysis(*tables, scene_ids)
    result = {'checkpoint_metadata': {'v3': runs[0][1], 'gtrs': runs[1][1]}, 'complete_frames': len(delta),
              'counterfactual_warning': 'Uses future ground truth; diagnostic only, no weights or scores deployed.',
              'runs': summaries, 'paired': paired}
    write_json(args.out / 'summary.json', result)
    rows = []
    for i in range(len(delta)):
        row = dict(index=int(tables[0]['index'][i]), token=str(tables[0]['token'][i]), scene_id=int(scene_ids[i]),
                   delta_l2=float(delta[i]), category=str(category[i]), gt_length=float(tables[0]['gt_length'][i]))
        for name, t in zip(('v3', 'gtrs'), tables):
            for choice in ('selected', 'oracle', 'dominated_alt'):
                j = int(t[choice][i])
                row[f'{name}_{choice}_index'] = j
                row[f'{name}_{choice}_ade'] = float(t['ade'][i, j])
                row[f'{name}_{choice}_l2'] = float(t['l2'][i, j])
                row[f'{name}_{choice}_score'] = float(t['score_parts'][i, j].sum())
                for d, metric in enumerate(METRICS):
                    row[f'{name}_{choice}_{metric}_true'] = float(t['truth'][i, j, d])
                    row[f'{name}_{choice}_{metric}_pred'] = float(t['q'][i, j, d])
                    row[f'{name}_{choice}_{metric}_valid'] = bool(t['mask'][i, j, d])
            row[f'{name}_dominated_ade_gain'] = float(t['dominated_ade_gain'][i])
            row[f'{name}_dominated_l2_gain'] = float(t['dominated_l2_gain'][i])
        rows.append(row)
    with (args.out / 'paired_frames.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(args.out / 'choices.npz', **{f'{run}_{name}': idx for run, methods in choices.items() for name, idx in methods.items()})
    write_json(args.out / 'verified.json', dict(passed=True, complete_frames=len(delta), tokens_paired=True,
               production_scores_reconstructed=True, selected_geometry_recomputed_on_cpu=True,
               input_identity=identity, preflight=args.preflight))
    print(json.dumps({'paired': paired, 'production': {k: v['production'] for k, v in summaries.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
