"""Render the measured 100-update MMP gate losses; no inference or training."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-dir', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
rows = [json.loads(line) for line in (a.run_dir/'rank0.jsonl').read_text().splitlines()]
assert len(rows) == 100 and [r['step'] for r in rows] == list(range(1, 101))
keys = ['loss_depth', 'loss_im_reg', 'loss_im_cls', 'loss_distill', 'loss_coll', 'loss_road', 'loss_safety_cls']
fig, axes = plt.subplots(4, 2, figsize=(13, 12))
steps = np.arange(1, 101)
for ax, key in zip(axes.flat, keys):
    values = np.array([r[key] for r in rows])
    ax.plot(steps, values, color='tab:blue', alpha=.4, label='Per update')
    ax.plot(steps[9:], np.convolve(values, np.ones(10)/10, mode='valid'), color='black', label='10-update mean')
    ax.set(title=key, xlabel='Optimizer update', ylabel='Weighted training loss')
    ax.grid(alpha=.2)
ax = axes.flat[-1]
pred = np.array([r['pred_distance'] for r in rows])
gt = np.array([r['gt_distance'] for r in rows])
ax.plot(steps, pred/gt, color='tab:green')
ax.set(title='Selected trajectory progress (training batches)', xlabel='Optimizer update', ylabel='Predicted / GT distance')
ax.grid(alpha=.2)
axes.flat[0].legend()
fig.suptitle('FB-BEV MMP gate 5 | 4 x 8 | FP32/TF32 | depth weight 0.2 during this run')
fig.tight_layout()
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=150)
print(json.dumps(dict(last10_progress_ratio=float(pred[-10:].sum()/gt[-10:].sum()),
                      final_progress_ratio=float(pred[-1]/gt[-1]),
                      max_loss_road=float(max(r['loss_road'] for r in rows)),
                      max_grad_norm=float(max(r['grad_norm'] for r in rows))), indent=2))
