"""Plot the measured 100-update gate losses, global gradients and timings."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.iterations.read_text().splitlines()]
    step = [r['update'] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, name in zip(axes[0], ('sub', 'rank', 'im')):
        values = np.array([r['losses'][name] for r in rows])
        ax.plot(step, values, alpha=.45, lw=1, label='per step')
        if len(values) >= 10:
            ax.plot(step[9:], np.convolve(values, np.ones(10)/10, 'valid'), lw=2, label='10-step mean')
        ax.set_title('L_' + name)
        ax.legend(frameon=False)
    ax = axes[1, 0]
    for name in ('sub', 'rank', 'im'):
        ax.plot(step, [r['gradient_norms'][name] for r in rows], label=name)
    ax.plot(step, [r['total_gradient_norm'] for r in rows], color='k', alpha=.5, label='total before clip')
    ax.set_yscale('log')
    ax.set_title('Global batch gradient L2 norms')
    ax.legend(frameon=False)
    ax = axes[1, 1]
    ax.axhspan(.1, 10, color='green', alpha=.12)
    ax.plot(step, [r['rank_sub_ratio'] for r in rows])
    ax.set_yscale('log')
    ax.set_title('grad(L_rank) / grad(L_sub)')
    ax = axes[1, 2]
    ax.plot(step, [r['step_seconds_max_rank'] for r in rows], label='including diagnostics')
    ax.plot(step, [r['production_seconds_max_rank'] for r in rows], label='diagnostics subtracted')
    ax.set_title('Max-rank step time (s)')
    ax.legend(frameon=False)
    for ax in axes.flat:
        ax.set_xlabel('Optimizer update')
        ax.grid(alpha=.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
