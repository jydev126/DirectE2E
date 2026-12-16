"""CPU-only verification and plots from the real V4-A 100-update gate."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def verify(root):
    import tensorboard.compat
    from tensorboard.compat import tensorflow_stub
    tensorboard.compat.tf = tensorflow_stub
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    summary = json.loads((root/'summary.json').read_text())
    data = (root/'iterations.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest() != summary['log_sha256']:
        raise ValueError('Gate log changed')
    rows = [json.loads(line) for line in data.splitlines()]
    assert [r['update'] for r in rows] == list(range(1, 101))
    tb = EventAccumulator(str(root/'tb'), size_guidance={'scalars': 0}).Reload()
    series = {}
    for r in rows:
        values = {'train/'+k: v for k, v in r['losses'].items()}
        values.update({'grad/'+k: v for k, v in r['grads'].items()})
        values.update({'train/total': r['total'], 'train/lr': r['lr'], 'train/grad': r['grad_preclip']})
        for key, val in values.items():
            series.setdefault(key, []).append(val)
    assert set(series) == set(tb.Tags()['scalars'])
    for key, vals in series.items():
        events = tb.Scalars(key)
        assert [e.step for e in events] == list(range(1, 101))
        assert np.isfinite(vals).all()
        np.testing.assert_array_equal([e.value for e in events], np.array(vals, dtype=np.float32))
    print(f'Checked {len(series)} x 100 scalars against TensorBoard')
    return series


def plot(series, dest):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bbc7cf', 'text.color': '#162e42', 'axes.labelcolor': '#385064',
                         'xtick.color': '#385064', 'ytick.color': '#385064'})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = np.arange(1, 101)
    for ax, title in zip((a, b), ('Weighted loss', 'Gradient norms before clipping')):
        ax.set_title(title, loc='left', fontweight='bold', pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e7ec')
        ax.set(xlabel='Optimizer update', xlim=(0, 100), xticks=[1, 20, 40, 60, 80, 100])
    loss = np.array(series['train/total'])
    a.plot(x, loss, color='#9ab9cd', linewidth=1.2, label='Per step')
    means = loss.reshape(5, 20).mean(axis=1)
    a.stairs(means, np.arange(0, 101, 20), baseline=None, lw=2.4, color='#00577c', label='20-step mean')
    a.set_ylim(np.floor(loss.min())-1, np.ceil(loss.max())+3)
    for step, mean in zip(range(10, 100, 20), means):
        a.text(step, a.get_ylim()[1]-1.6, f'{mean:.2f}', color='#00577c',
               ha='center', fontweight='bold')
    a.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.2))
    for k, color in zip(('backbone', 'lifting', 'planner', 'scorer'), ('#12668c', '#12826e', '#cc6126', '#845199')):
        b.plot(x, series['grad/'+k], color=color, label=k.capitalize(), lw=1.35)
    b.set_yscale('log')
    b.set_ylabel('L2 norm (log scale)')
    b.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(.5, -.2), columnspacing=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('gate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(verify(args.gate), args.output)
