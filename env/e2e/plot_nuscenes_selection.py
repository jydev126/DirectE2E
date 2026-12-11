"""Render paired nuScenes candidate-selection diagnostics and transparent case choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from env.e2e.compare_nuscenes_selection import load_run, run_diagnostics, selected, score_parts, summarize_choice, METRICS, BINARY
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos


def native_pair(v3, gtrs, tokens, indices, delta, out):
    by_run = {}
    for name, root in [('v3', v3), ('gtrs', gtrs)]:
        paths = sorted(root.glob('native_rank[0-3].jsonl'))
        if not paths:
            paths = sorted(root.glob('native_available_rank[0-3].jsonl'))
        assert len(paths) == 4
        rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
        lookup = {r['index']: r for r in rows}
        assert len(rows) == len(lookup)
        ordered = [lookup[int(i)] for i in indices]
        assert [r['token'] for r in ordered] == tokens.tolist()
        assert all(all(k in r for k in ('CR_3', 'CCR_3', 'L2_3')) for r in ordered)
        by_run[name] = ordered
    summary = {'frames': len(indices), 'note': 'Native footprint CR/CCR; same 5119 complete-future frames.'}
    for name, rows in by_run.items():
        summary[name] = {k: float(np.mean([r[k] for r in rows])) for k in
                         [f'{kind}_{h}' for kind in ('L2', 'CR', 'CCR') for h in (1, 2, 3)]}
        for kind in ('L2', 'CR', 'CCR'):
            summary[name][kind + '_average'] = float(np.mean([summary[name][f'{kind}_{h}'] for h in (1, 2, 3)]))
    summary['transitions'] = {}
    for kind in ('CR', 'CCR'):
        x = np.array([r[kind + '_3'] > 0 for r in by_run['v3']])
        y = np.array([r[kind + '_3'] > 0 for r in by_run['gtrs']])
        summary['transitions'][kind + '_3'] = {'removed': int((x & ~y).sum()), 'added': int((~x & y).sum()),
                                              'both': int((x & y).sum()), 'neither': int((~x & ~y).sum()),
                                              'removed_and_l2_worse': int((x & ~y & (delta > .1)).sum())}
    (out / 'native_paired.json').write_text(json.dumps(summary, indent=2) + '\n')
    return by_run


def score_counterfactuals(tables, out):
    result = {'note': 'GT-assisted diagnostics only. Inactive DDC is neutral by the label definition; no deployed policy changes.', 'runs': {}}
    for name, t in tables.items():
        q, truth, mask = t['q'], t['truth'], t['mask']
        variants = {}
        q_ddc = q.copy(); q_ddc[..., 5] = truth[..., 5]
        variants['oracle_DDC_including_inactive_neutral'] = q_ddc
        q_inactive = q.copy(); q_inactive[..., 5] = np.where(mask[..., 5], q[..., 5], 1.)
        variants['neutralize_only_inactive_DDC'] = q_inactive
        q_all = np.where(mask, truth, q); q_all[..., 5] = truth[..., 5]
        variants['oracle_all_including_inactive_DDC_neutral'] = q_all
        q_ep = q.copy(); q_ep[..., 3] = np.where(t['gt_length'][:, None] < 2., 1., q[..., 3])
        variants['neutralize_EP_on_GT_shorter_than_2m'] = q_ep
        q_both = q_ep.copy(); q_both[..., 5] = q_inactive[..., 5]
        variants['neutralize_short_EP_and_inactive_DDC'] = q_both
        r = {key: summarize_choice(t, score_parts(value, t['log_im']).sum(-1).argmax(-1)) for key, value in variants.items()}
        stopped = t['gt_length'] < .5
        r['stopped_candidate_scores'] = {}
        for choice, idx in [('selected', t['selected']), ('nearest_expert', t['oracle']), ('imitation_top1', t['log_im'].argmax(-1))]:
            r['stopped_candidate_scores'][choice] = {
                'predicted_quality_mean': dict(zip(METRICS, selected(q, idx)[stopped].mean(0).tolist())),
                'actual_quality_mean': dict(zip(METRICS, selected(truth, idx)[stopped].mean(0).tolist())),
                'quality_mask_rate': dict(zip(METRICS, selected(mask, idx)[stopped].mean(0).tolist())),
                'mean_imitation_probability': float(np.exp(selected(t['log_im'], idx)[stopped]).mean()),
            }
        result['runs'][name] = r
    (out / 'score_term_counterfactuals.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('analysis', 'v3', 'gtrs', 'cache', 'data-root', 'figures'):
        p.add_argument('--' + arg, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--skip-native', action='store_true')
    mode.add_argument('--native-only', action='store_true')
    mode.add_argument('--scores-only', action='store_true')
    a = p.parse_args()
    a.figures.mkdir(parents=True, exist_ok=True)
    tables, raw = {}, {}
    for name, root in [('v3', a.v3), ('gtrs', a.gtrs)]:
        with np.load(a.analysis / f'{name}_all64.npz') as f:
            tables[name] = {k: f[k] for k in f.files}
        run_diagnostics(tables[name])
        d, _ = load_run(root)
        order = np.searchsorted(d['index'], tables[name]['index'])
        raw[name] = {k: v[order] for k, v in d.items()}
    v, g = tables['v3'], tables['gtrs']
    vi, gi = v['selected'], g['selected']
    vy, gy = selected(v['truth'], vi), selected(g['truth'], gi)
    vm, gm = selected(v['mask'], vi), selected(g['mask'], gi)
    vl2, gl2 = selected(v['l2'], vi), selected(g['l2'], gi)
    delta = gl2 - vl2
    cf = score_counterfactuals(tables, a.analysis)
    if a.scores_only:
        print(json.dumps(cf, indent=2))
        return
    native = {} if a.skip_native else native_pair(a.v3, a.gtrs, v['token'], v['index'], delta, a.analysis)
    for name, expected in [('v3', vl2), ('gtrs', gl2)]:
        if native:
            actual = np.array([sum(r[f'L2_{h}'] for h in (1, 2, 3))/3 for r in native[name]])
            assert np.max(np.abs(actual-expected)) < 1e-5, 'Native L2 does not match paired saved trajectories'
    if a.native_only:
        case_path = a.analysis / 'cases.json'
        cases = json.loads(case_path.read_text())
        lookup = {int(index): i for i, index in enumerate(v['index'])}
        for case in cases:
            case['native_selected'] = {name: rows[lookup[case['index']]] for name, rows in native.items()}
        case_path.write_text(json.dumps(cases, indent=2) + '\n')
        print((a.analysis / 'native_paired.json').read_text())
        return
    same_masks = (vm == gm).all(-1)
    no_worse = ((gy >= vy - 1e-6) | (~vm)).all(-1) & same_masks
    gain = g['dominated_l2_gain']
    if native:
        native_gain = np.array([r['CR_3'] > 0 for r in native['v3']]) & np.array([r['CR_3'] == 0 for r in native['gtrs']])
        collision_case = ('Native footprint collision removed', native_gain & (delta > .1), 'median L2 regression')
    else:
        collision_case = ('Geometric collision removed', (vy[:, 0] < .5) & (gy[:, 0] > .5) & no_worse & (delta > .01), 'median L2 regression')
    criteria = [
        ('Stopped: avoidable selection error', (g['gt_length'] < .5) & (gain > .1) & (delta > .1), 'largest L2 regression'),
        ('Moving: avoidable selection error', (g['gt_length'] >= .5) & (gain > .1) & (delta > .1), 'largest L2 regression'),
        collision_case,
        ('Road / TTC gain: measured tradeoff', ((gy[:, 1] > vy[:, 1]) | (gy[:, 2] > vy[:, 2])) & no_worse & (delta > .01), 'median L2 regression'),
    ]
    infos = IndexedSerializedInfos(str(a.data_root / 'bev-next-nuscenes_infos_val.pkl'))
    scenes = np.cumsum(np.asarray(infos.starts, dtype=bool))[v['index']]
    scene_table = {r['token']: r['name'] for r in json.loads((a.data_root / 'v1.0-trainval/scene.json').read_text())}
    sample_scenes = {r['token']: r['scene_token'] for r in json.loads((a.data_root / 'v1.0-trainval/sample.json').read_text())}
    case_indices, chosen_scenes = [], set()
    for title, mask, rule in criteria:
        candidates = np.flatnonzero(mask)
        different = np.array([i for i in candidates if int(scenes[i]) not in chosen_scenes], dtype=int)
        if len(different):
            candidates = different
        if not len(candidates):
            continue
        ordered = candidates[np.argsort(delta[candidates])]
        i = int(ordered[-1] if rule.startswith('largest') else ordered[len(ordered)//2])
        chosen_scenes.add(int(scenes[i]))
        case_indices.append((title, i, rule, int(mask.sum())))

    vc = a.cache / 'val'
    sdf = np.load(vc / 'sdf.npy', mmap_mode='r')
    boxes = np.load(vc / 'future_boxes.npy', mmap_mode='r')
    valid = np.load(vc / 'future_valid.npy', mmap_mode='r')
    cases = []
    fig, axes = plt.subplots(1, len(case_indices), figsize=(5.2*len(case_indices), 6.6), squeeze=False)
    for ax, (title, i, rule, candidate_count) in zip(axes.flat, case_indices):
        index, token = int(v['index'][i]), str(v['token'][i])
        scene = scene_table[sample_scenes[token]]
        gt = raw['v3']['target'][i, :, :2]
        trajs = {'Expert': gt, 'v3 selected': raw['v3']['poses'][i, :, :2],
                 'GTRS selected': raw['gtrs']['poses'][i, :, :2],
                 'GTRS best ADE': raw['gtrs']['layer2_traj'][i, g['oracle'][i]],
                 'GTRS non-worse alternative': raw['gtrs']['layer2_traj'][i, g['dominated_alt'][i]]}
        all_paths = np.concatenate(list(trajs.values()))
        fmin, fmax = min(-3, all_paths[:, 0].min()-3), max(8, all_paths[:, 0].max()+5)
        lateral = max(6, float(np.abs(all_paths[:, 1]).max()+3))
        ax.imshow(sdf[index] > 0, origin='lower', extent=(-36, 36, -20, 52),
                  cmap='Greys_r', vmin=-.3, vmax=1.1, alpha=.35)
        # Display cached map with x-forward as the vertical axis.
        ax.images[-1].set_data((sdf[index] > 0).T)
        for actor, actor_valid in zip(boxes[index], valid[index]):
            for t, (box, good) in enumerate(zip(actor, actor_valid)):
                if not good or not (fmin-5 < box[0] < fmax+5 and abs(box[1]) < lateral+4):
                    continue
                xy, length, width, yaw = box[:2], box[2], box[3], box[4]
                corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length/2, width/2]
                rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
                corners = corners @ rot.T + xy
                ax.add_patch(Polygon(corners[:, ::-1], facecolor='#c14b4b', edgecolor='#a33a3a', alpha=.04+.015*t, lw=.6))
        styles = [('Expert', '#222222', '-', 2.3), ('v3 selected', '#d4781c', '-', 2),
                  ('GTRS selected', '#22876b', '-', 2), ('GTRS best ADE', '#777777', ':', 1.5),
                  ('GTRS non-worse alternative', '#8553b7', '--', 1.8)]
        for name, color, ls, lw in styles:
            xy = np.vstack((np.zeros((1, 2)), trajs[name]))
            ax.plot(xy[:, 1], xy[:, 0], marker='.', color=color, ls=ls, lw=lw, label=name)
        ax.scatter([0], [0], color='#222222', marker='^', s=40)
        ax.set(xlim=(lateral, -lateral), ylim=(fmin, fmax), aspect='equal', xlabel='Lateral y (m)', ylabel='Forward x (m)')
        ax.grid(alpha=.15)
        ax.set_title(f'{title}\n{scene} / index {index}\nL2: {vl2[i]:.2f} -> {gl2[i]:.2f} m', fontsize=10)
        case = {'title': title, 'index': index, 'token': token, 'scene': scene,
                'selection_rule': rule, 'eligible_case_count': candidate_count, 'delta_l2': float(delta[i]),
                'gt_length': float(g['gt_length'][i]), 'models': {},
                'native_selected': {name: rows[i] for name, rows in native.items()}}
        for name, table in tables.items():
            detail = {}
            for choice in ('selected', 'oracle', 'dominated_alt'):
                j = int(table[choice][i])
                detail[choice] = dict(candidate=j, l2=float(table['l2'][i, j]), ade=float(table['ade'][i, j]),
                                     score=float(table['score_parts'][i, j].sum()),
                                     predicted=dict(zip(METRICS, table['q'][i, j].tolist())),
                                     actual=dict(zip(METRICS, table['truth'][i, j].tolist())),
                                     valid=dict(zip(METRICS, table['mask'][i, j].tolist())),
                                     score_parts=table['score_parts'][i, j].tolist(),
                                     min_clearance=float(table['min_clearance'][i, j]) if np.isfinite(table['min_clearance'][i, j]) else None,
                                     trajectory=raw[name]['layer2_traj'][i, j].tolist())
            case['models'][name] = detail
        cases.append(case)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.suptitle('Same-frame trajectories: ranking errors and measured safety tradeoffs', fontsize=16)
    fig.text(.5, .06, 'Red footprints: annotated actors at 0.5-3.0 s (overlaid); geometric conclusions use time-matched labels, not this overlay alone.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .94))
    fig.savefig(a.figures / 'paired_cases.png', dpi=160)
    plt.close(fig)

    # Signed terms exactly add to the selected-minus-alternative score margin.
    sel_parts = selected(g['score_parts'], gi)
    alt_parts = selected(g['score_parts'], g['dominated_alt'])
    mask = gain > .1
    term_names = ['NC', 'DAC', 'EP/TTC/Comfort', 'DDC', 'Imitation', 'Imitation corridor']
    terms = sel_parts - alt_parts
    margin = terms.sum(-1)
    assert (margin[mask] >= -2e-5).all()
    details = {'dominated_frames': int(mask.sum()), 'term_names': term_names,
               'mean_signed_selected_minus_alternative': terms[mask].mean(0).tolist(),
               'largest_supporting_term_counts': {name: int((terms[mask].argmax(-1) == j).sum()) for j, name in enumerate(term_names)},
               'mean_l2_gain': float(gain[mask].mean()), 'mean_score_margin': float(margin[mask].mean())}
    (a.analysis / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    (a.analysis / 'score_margin_diagnosis.json').write_text(json.dumps(details, indent=2) + '\n')
    print(json.dumps({'cases': [{k: v for k, v in c.items() if k != 'models'} for c in cases], 'score_margin': details}, indent=2))


if __name__ == '__main__':
    main()
