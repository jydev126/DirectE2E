"""Audit TensorBoard scalars against JSONL and plot completed nuScenes runs on CPU.

Run with the existing TensorBoard/matplotlib environment. This does not load models.
Training summaries describe logged updates, not all-update epoch averages.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


VAL_KEYS = (
    'l2_1s', 'l2_2s', 'l2_3s', 'avg_l2', 'minade_3s',
    'complete_samples', 'total_samples', 'collision_rate',
    'dac_rate', 'ddc_rate', 'progress_ratio',
)
TRAIN_KEYS = (
    'total', 'im_reg', 'im_cls', 'distill', 'coll', 'road', 'ddc',
    'subscore', 'depth', 'grad_norm', 'progress_ratio',
    'sub_gen', 'sub_aug', 'neg_gen', 'neg_aug',
)
COLORS = ('#3478b8', '#d4781c', '#22876b')


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read_run(label, root):
    # Explicit stub avoids importing TensorFlow or a device runtime.
    import tensorboard.compat
    from tensorboard.compat import tensorflow_stub
    tensorboard.compat.tf = tensorflow_stub
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    starts = [r for r in rows if r['event'] == 'start']
    epochs = [r for r in rows if r['event'] == 'epoch']
    updates = [r for r in rows if r['event'] == 'update']
    cfg = json.loads((root / 'resolved_config.json').read_text())
    completed = json.loads((root / 'completed.json').read_text())
    assert len(starts) == 1 and len(epochs) == cfg['epochs']
    assert [r['epoch'] for r in epochs] == list(range(1, cfg['epochs'] + 1))
    assert len({r['step'] for r in updates}) == len(updates)
    assert not [r for r in rows if r['event'] == 'stop']
    assert completed['step'] == completed['ema_updates'] == starts[0]['total_updates']
    assert epochs[-1]['step'] == updates[-1]['step'] == completed['step']
    assert all(r['complete_samples'] == 5119 and r['total_samples'] == 6019 for r in epochs)

    events = EventAccumulator(str(root / 'tb'), size_guidance={'scalars': 0}).Reload()
    series = {tag: [dict(step=e.step, value=e.value, wall_time=e.wall_time)
                    for e in events.Scalars(tag)] for tag in events.Tags()['scalars']}
    expected = {}
    for r in updates:
        for k in TRAIN_KEYS:
            if k in r:
                expected.setdefault('train/' + k, []).append((r['step'], r[k]))
    for r in epochs:
        for k in VAL_KEYS:
            expected.setdefault('val/' + k, []).append((r['step'], r[k]))
            expected.setdefault('val_raw/' + k, []).append((r['step'], r['raw_val'][k]))
    assert set(expected) == set(series), (set(expected) - set(series), set(series) - set(expected))
    max_abs_diff = 0.0
    for tag, points in expected.items():
        actual = series[tag]
        assert len(points) == len(actual), (tag, len(points), len(actual))
        for (step, value), event in zip(points, actual):
            assert event['step'] == step and math.isfinite(event['value'])
            assert math.isclose(value, event['value'], rel_tol=2e-6, abs_tol=1e-7), (tag, step)
            max_abs_diff = max(max_abs_diff, abs(value - event['value']))

    def stats(records):
        return {k: {'mean': statistics.mean(r[k] for r in records),
                    'median': statistics.median(r[k] for r in records),
                    'min': min(r[k] for r in records), 'max': max(r[k] for r in records)}
                for k in TRAIN_KEYS if k in records[0]}

    grad = [r['grad_norm'] for r in updates]
    files = [root / k for k in ('metrics.jsonl', 'resolved_config.json', 'completed.json', 'train.log')]
    files += sorted((root / 'tb').glob('events.out.tfevents.*'))
    summary = {
        'label': label, 'run': str(root), 'config': cfg, 'start': starts[0],
        'completed': completed, 'final_ema': {k: epochs[-1][k] for k in VAL_KEYS},
        'final_raw': epochs[-1]['raw_val'],
        'best_ema_avg_l2': min(epochs, key=lambda r: r['avg_l2']),
        'best_ema_collision': min(epochs, key=lambda r: r['collision_rate']),
        'selection_ade_gap_final': epochs[-1]['l2_3s'] - epochs[-1]['minade_3s'],
        'logged_updates': len(updates),
        'logged_grad_clip_fraction': sum(v > cfg['grad_clip'] for v in grad) / len(grad),
        'logged_road_above_one': sum(r['road'] > 1 for r in updates),
        'last_50_logged_updates': stats(updates[-50:]),
        'logged_epoch_stats': {str(ep): stats([r for r in updates if r['epoch'] == ep])
                               for ep in range(1, cfg['epochs'] + 1)},
        'tensorboard_audit': {'tags': len(series), 'scalar_points': sum(map(len, series.values())),
                              'max_abs_float32_difference': max_abs_diff, 'passed': True},
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    return summary, epochs, updates, series


def plot_runs(runs, figure_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.facecolor': 'white', 'savefig.dpi': 170})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    panels = [
        ('avg_l2', 'Selected trajectory: average L2', 'm (lower is better)', 1),
        ('minade_3s', 'Best of 64 candidates: 3 s ADE', 'm (lower is better)', 1),
        ('collision_rate', 'Selected trajectory: geometric collision', '% (lower is better; log scale)', 100),
        ('dac_rate', 'Selected trajectory: drivable compliance', '% (higher is better)', 100),
        ('selection_gap', 'Selected ADE minus best-candidate ADE', 'm (lower is better)', 1),
        ('progress_ratio', 'Distance traveled / expert distance', 'ratio (aggregate, all valid prefixes)', 1),
    ]
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        for (summary, epochs, _, _), color in zip(runs, COLORS):
            vals = [(r['l2_3s'] - r['minade_3s']) if key == 'selection_gap' else r[key] * scale for r in epochs]
            ax.plot([r['epoch'] for r in epochs], vals, '.-', color=color, label=summary['label'], lw=2, ms=6)
        ax.set(title=title, ylabel=ylabel, xlabel='Epoch', xticks=[1, 2, 4, 6, 8, 10, 12])
        ax.grid(alpha=.22)
        if key == 'collision_rate':
            ax.set_yscale('log')
            ax.set_yticks([.5, 1, 2, 4, 8])
            ax.yaxis.set_major_formatter(ScalarFormatter())
        if key == 'progress_ratio':
            ax.axhline(1, color='#666666', lw=1, ls='--')
    fig.suptitle('nuScenes: EMA validation aligned by epoch', fontsize=17, y=.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .945), ncol=3, frameon=False)
    fig.text(.5, .012, 'Same 5,119 complete-future frames for L2/safety; 6,019 frames for progress. Geometric collision is not native CR.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .89))
    fig.savefig(figure_dir / 'validation.png')
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.2))
    panels = [('im_reg', 'Trajectory regression'), ('distill', 'Pseudo-trajectory distillation'),
              ('im_cls', 'Imitation classification (different targets)'), ('subscore', 'Quality BCE (different candidate sets)'),
              ('depth', 'Weighted depth loss'), ('road', 'Road penalty'),
              ('grad_norm', 'Gradient norm BEFORE clipping'), ('total', 'Total loss (not directly comparable)'),
              ('progress_ratio', 'Training distance ratio')]
    for ax, (key, title) in zip(axes.flat, panels):
        for (summary, _, updates, _), color in zip(runs, COLORS):
            if key not in updates[0]:
                continue
            stats = summary['logged_epoch_stats']
            xs = list(range(1, 13))
            ax.plot(xs, [stats[str(ep)][key]['median'] for ep in xs], '.-', color=color, label=summary['label'], lw=2)
            if key in ('grad_norm', 'road'):
                ax.scatter([r['step'] / summary['start']['updates_per_epoch'] for r in updates],
                           [r[key] for r in updates], color=color, s=5, alpha=.16)
        if key in ('grad_norm', 'road'):
            ax.set_yscale('log')
        if key == 'grad_norm':
            ax.axhline(35, color='#666666', ls='--', lw=1)
        if key == 'progress_ratio':
            ax.axhline(1, color='#666666', ls='--', lw=1)
        ax.set(title=title, xlabel='Epoch', xticks=[1, 2, 4, 6, 8, 10, 12])
        ax.grid(alpha=.22)
    fig.suptitle('Training: per-epoch medians of logged updates', fontsize=17, y=.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .958), ncol=3, frameon=False)
    fig.text(.5, .01, 'Dots in road/gradient panels show sampled updates. Logs: steps 1-10, every 20 steps, final step. Not all-update averages.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, .92))
    fig.savefig(figure_dir / 'training.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', nargs=2, metavar=('LABEL', 'PATH'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--figure-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    runs = [read_run(label, Path(path)) for label, path in args.run]
    dump_json(args.out / 'summary.json', [r[0] for r in runs])
    dump_json(args.out / 'tensorboard_scalars.json', {r[0]['label']: r[3] for r in runs})
    with (args.out / 'validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run', 'weights', 'epoch', 'step', *VAL_KEYS])
        writer.writeheader()
        for summary, epochs, _, _ in runs:
            for row in epochs:
                for weights, values in [('ema', row), ('raw', row['raw_val'])]:
                    writer.writerow(dict(run=summary['label'], weights=weights, epoch=row['epoch'], step=row['step'],
                                         **{k: values[k] for k in VAL_KEYS}))
    plot_runs(runs, args.figure_dir)
    print(json.dumps({r[0]['label']: r[0]['tensorboard_audit'] for r in runs}, indent=2))


if __name__ == '__main__':
    main()
