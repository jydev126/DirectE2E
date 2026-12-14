"""Compare saved NAVSIM training events and EMA validation summaries on CPU."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    'v4': ('navsim_v4_kinematic.json', '#C44218'),
    'v3': ('navsim_v3_potential.json', '#1263AA'),
    'depth': ('navsim_depth.json', '#078471'),
    'base': ('navsim_base.json', '#8554AE'),
    'v2a': ('bev_planner_v2a.json', '#59687C'),
}
DARK, MUTED, GRID = '#142E45', '#465E74', '#DCE4EB'
STEPS = 2660
EPOCHS = (1, 2, 3, 4)
N = STEPS * len(EPOCHS)
PARTS = ['rec', 'depth', 'scorer', 'road', 'veh', 'smooth']


def read_run(path, run):
    event, = path.glob('events.out.tfevents.*')
    tb = EventAccumulator(str(event), size_guidance={'scalars': 0}).Reload()
    series = {k: [(e.step, e.value) for e in tb.Scalars(k) if e.step <= N]
              for k in tb.Tags()['scalars']}
    modern = run in ('v3', 'v4')
    mapping = (dict(total='total', grad='grad', lr='lr', **{k: k for k in PARTS}) if modern
               else dict(total='loss_total', grad='grad_norm_pre_clip', lr='lr_head'))
    train = {}
    for key, tag in mapping.items():
        steps, vals = zip(*series['train/' + tag])
        assert list(steps) == list(range(20, N + 1, 20)) and np.isfinite(vals).all()
        train[key] = np.array(vals)
    if modern:
        records = []
        for ep in (2, 4):
            rec = json.loads((path / f'geometry_{ep}.json').read_text())
            ckpt = json.loads((path / f'epoch_{ep}.json').read_text())
            assert rec['epoch'] == ckpt['epoch'] == ep and ckpt['step'] == ep * STEPS
            assert rec['checkpoint_sha256'] == ckpt['sha256']
            assert rec['frames'] == 18179 and rec['candidates'] == 18179 * 64
            records.append(rec)
        keys = ['selected_ADE', 'minADE']
    else:
        rows = [json.loads(s) for s in (path / 'metrics.jsonl').read_text().splitlines()]
        records = [r for r in rows if r['event'] == 'epoch' and r['epoch'] <= 4]
        assert [r['epoch'] for r in records] == list(EPOCHS)
        assert all(r['samples'] == 18179 and r['step'] == r['epoch'] * STEPS for r in records)
        keys = ['ade', 'minade']
    for key in keys:
        obs = series['val/' + key]
        assert [s for s, _ in obs] == [r['epoch'] * STEPS for r in records]
        np.testing.assert_array_equal([v for _, v in obs], np.float32([r[key] for r in records]))
    val = {r['epoch']: [r[k] for k in keys] for r in records}
    return train, val, {r['manifest_sha256'] for r in records if modern}


def export(root, train, val):
    with (root / 'val.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'epoch', 'step', 'frames', 'selected_ADE_m', 'minADE_m', 'gap_m'])
        for run, points in val.items():
            for ep, (ade, best) in points.items():
                w.writerow([RUNS[run][0], ep, ep*STEPS, 18179, ade, best, ade-best])
    with (root / 'train.csv').open('w', newline='') as f:
        w = csv.writer(f)
        keys = ['total', 'grad', 'lr'] + PARTS
        w.writerow(['config', 'step'] + keys)
        for run, data in train.items():
            for i, step in enumerate(range(20, N+1, 20)):
                w.writerow([RUNS[run][0], step] + [data[k][i] if k in data else '' for k in keys])


def title(fig, title_text, note):
    fig.text(.052, .941, title_text, fontsize=24, weight='bold')
    fig.text(.052, .898, note, color=MUTED, fontsize=13)


def axes_style(ax):
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.spines[:].set_visible(False)


def val_figure(val, out):
    fig = plt.figure(figsize=(16, 9))
    title(fig, 'NAVSIM   /   前四轮验证集轨迹误差',
          'EMA 权重    ·    每次验证 18,179 帧    ·    每帧 64 条候选    ·    单位为米，越低越好')
    for x, filled, label in [(.75, False, '第 2 轮'), (.85, True, '第 4 轮')]:
        fig.add_artist(plt.Line2D([x], [.91], marker='o', ms=9, mew=2, mec=DARK,
                                 mfc=DARK if filled else 'white', transform=fig.transFigure))
        fig.text(x+.011, .904, label, fontsize=13)
    for j, (label, limits) in enumerate([('选中轨迹  ADE', (.61, 1.35)),
                                         ('候选最小误差  minADE', (.24, .369))]):
        ax = fig.add_axes([.263 + j*.36, .52, .33, .28])
        axes_style(ax)
        ax.set(xlim=limits, ylim=(-.5, 4.5), yticks=[])
        ax.set_title(label, fontsize=15, loc='left', pad=12)
        for i, (run, (cfg, c)) in enumerate(RUNS.items()):
            y = 4-i
            if not j:
                fig.text(.052, .52+.28*(y+.5)/5, cfg, color=c, fontsize=13, va='center', weight='bold')
            a, b = [val[run][ep][j] for ep in (2, 4)]
            ax.axhline(y, color=GRID, zorder=0)
            ax.plot([b, a], [y, y], lw=3, color=c, alpha=.65)
            for v, sign in [(a, 1), (b, -1)]:
                ax.plot(v, y, 'o', ms=9, mec=c, mew=2, mfc='white' if sign==1 else c)
                ax.annotate(f'{v:.4f}', (v, y), (sign*10, 0), textcoords='offset points',
                            ha='left' if sign==1 else 'right', va='center', fontsize=12,
                            weight='bold' if sign==-1 else 'normal', color=c)
    xs = [.052, .298, .378, .458, .538, .625, .705, .785, .865, .943]
    headers = ['配置文件', *[f'ADE · {n}' for n in EPOCHS], *[f'min · {n}' for n in EPOCHS], '差距 · 4']
    for i, run in enumerate([None, *RUNS]):
        y = .411 - .052*i
        if i < 2:
            fig.add_artist(plt.Rectangle((.043, y-.025), .926, .052, color=DARK if not i else '#FFF1E9',
                                        transform=fig.transFigure, zorder=-1))
        if run:
            vals = [val[run].get(ep, [None, None])[j] for j in (0,1) for ep in EPOCHS]
            a, b = val[run][4]
            cells = [RUNS[run][0], *['—' if x is None else f'{x:.4f}' for x in vals], f'{a-b:.4f}']
        else:
            cells = headers
        for j, (x, t) in enumerate(zip(xs, cells)):
            fig.text(x, y, t, va='center', ha='center' if j else 'left', fontsize=12,
                     color='white' if not run else RUNS[run][1] if not j else DARK,
                     weight='bold' if i==1 or j==0 else 'normal')
    fig.text(.052, .075, '表头数字为轮次，min 表示 minADE，差距为选中轨迹 ADE 减去 minADE。横线连接第 2、4 轮实测点。', fontsize=12, color=MUTED)
    fig.text(.052, .034, '前两组仅在第 2、4 轮验证，空缺处未插值。各模型沿用自身选轨规则，几何误差不能替代官方 PDMS。', fontsize=12, color=MUTED)
    fig.savefig(out / 'val.png', dpi=160)
    plt.close(fig)


def train_figure(train, out):
    fig, axs = plt.subplots(3, 3, figsize=(16, 11))
    fig.subplots_adjust(left=.067, right=.967, bottom=.125, top=.78, wspace=.24, hspace=.54)
    title(fig, 'NAVSIM   /   前四轮 TensorBoard 训练曲线',
          '每轮 2,660 步，每 20 步记录一次。每条线用 532 个记录点，每 7 点取均值，横轴为已训练轮数。')
    for x, (cfg, c) in zip([.052, .267, .48, .662, .835], RUNS.values()):
        fig.text(x, .85, cfg, fontsize=12, weight='bold', color=c)
    panels = [('total', '总损失 / 本模型首轮均值'), ('grad', '裁剪前梯度范数'),
              ('lr', '学习率  (×10⁻⁴)'), ('rec', '轨迹重建'), ('depth', '深度'),
              ('scorer', '评分器'), ('road', '道路势能  ·  对数轴'),
              ('veh', '他车势能  ·  对数轴'), ('smooth', '平滑项  ·  对数轴')]
    x = np.arange(20, N+1, 20).reshape(-1, 7).mean(1) / STEPS
    for ax, (k, label) in zip(axs.flat, panels):
        axes_style(ax)
        ax.set_title(label, loc='left', fontsize=14, pad=10)
        ax.set(xlim=(0, 4), xticks=range(5))
        for epoch in (1, 2, 3):
            ax.axvline(epoch, color=GRID, lw=.7, ls='--')
        for run in reversed(RUNS):
            if k not in train[run]:
                continue
            z = train[run][k]
            if k == 'total':
                z = z / z[:STEPS//20].mean()
            if k == 'lr':
                z = z * 1e4
            ax.plot(x, z.reshape(-1, 7).mean(1), color=RUNS[run][1],
                    lw=2.25 if run in ('v3','v4') else 1.5,
                    ls='--' if run in ('base', 'v3') else '-')
        if k in ('smooth','road','veh'):
            ax.set_yscale('log')
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    fig.text(.052, .055, '首行比较五组训练趋势。学习率曲线重合为两组，V4 与 V3-A 计划训练 12 轮，其余三组训练 8 轮。', color=MUTED, fontsize=12)
    fig.text(.052, .023, '下两行只列 V4 与 V3-A 未加权的损失分项。两者的轨迹表示、道路采样和平滑项定义有差异，损失大小不用于模型排名。', color=MUTED, fontsize=12)
    fig.savefig(out / 'train.png', dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path, help='Directory with source/<run>/ event and JSON files')
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, val, manifests = {}, {}, set()
    for run in RUNS:
        train[run], val[run], hashes = read_run(args.data / 'source' / run, run)
        manifests.update(hashes)
    assert len(manifests) == 1
    export(args.data, train, val)
    mpl.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback', 'Noto Sans CJK SC'],
                         'text.color': DARK, 'axes.titlecolor': DARK})
    val_figure(val, args.out)
    train_figure(train, args.out)


if __name__ == '__main__':
    main()
