"""Generate the final same-candidate depth comparison and paired base control."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from env.e2e.listwise_cache import METRICS, atomic_json, digest, read


def bootstrap(values, logs):
    names, inverse = np.unique(logs, return_inverse=True)
    sums, counts = np.bincount(inverse, weights=values), np.bincount(inverse)
    picks = np.random.default_rng(0).integers(len(names), size=(5000, len(names)))
    means = sums[picks].sum(-1) / counts[picks].sum(-1)
    return dict(delta=float(values.mean()), ci95=np.quantile(means, [.025, .975]).tolist(), logs=len(names))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    args = parser.parse_args()
    gate = read(args.root / 'stage2_gate/release.json')
    train = args.root / 'stage3_train'
    epochs = [read(train / f'val_epoch_{i}.json') for i in range(1, 9)]
    result = read(args.test / 'results.json')
    verified = read(args.test / 'official/verified.json')
    if not gate['passed'] or verified['samples'] != 12146 or verified['max_table_error'] >= 1e-6:
        raise ValueError('Cannot report a completed result without all gates')
    choices = np.load(args.test / 'choices.npz')
    depth_path = Path('eval_results/e2e/navsim_depth_scorer/depth_all64.npz')
    base_path = Path('eval_results/e2e/navsim_base_final_ema_pdms_raw/all64_pdm_table.npz')
    meta_path = Path('eval_results/e2e/navsim_depth_scorer/navtest_metadata.npz')
    depth, base, meta = np.load(depth_path), np.load(base_path), np.load(meta_path)
    tokens = choices['tokens']
    if any(not np.array_equal(tokens, t['tokens']) for t in (depth, base, meta)):
        raise ValueError('Paired control token order mismatch')
    rows = np.arange(len(tokens))
    selected = choices['selected']
    scores = {
        'base_native_different_generator': base['metrics'][rows, base['selected']].astype(float),
        'depth_native_original': depth['metrics'][rows, depth['selected']].astype(float),
        'depth_native_ddc0_imi003': depth['metrics'][rows, choices['native_alternative']].astype(float),
        'listwise_ema': depth['metrics'][rows, selected].astype(float),
        'depth_64_oracle': depth['metrics'][rows, depth['metrics'][..., 6].argmax(-1)].astype(float)}
    means = {name: dict(zip(METRICS, values.mean(0).tolist())) for name, values in scores.items()}
    differences = {name: bootstrap(scores['listwise_ema'][:, 6] - values[:, 6], meta['log_names'])
                   for name, values in scores.items() if name not in ('listwise_ema', 'depth_64_oracle')}
    ade = np.linalg.norm(depth['poses64'][..., :2] - meta['target'][:, None, :, :2], axis=-1).mean(-1)
    result.update(comparison=means, paired_log_bootstrap=differences,
        selected_ADE_m=float(ade[rows, selected].mean()), native_ADE_m=float(ade[rows, depth['selected']].mean()),
        candidate_min_ADE_m=float(ade.min(-1).mean()), official_verification=verified,
        all_val_epochs=epochs, stage2_release_sha256=digest(args.root / 'stage2_gate/release.json'),
        reference_sha256={str(p): digest(p) for p in (depth_path, base_path, meta_path)})
    atomic_json(args.test / 'delivery.json', result)
    figdir = Path('figure/e2e/navsim_depth_listwise_scorer')
    figdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(range(1, 9), [e['scorer']['means']['PDMS'] for e in epochs], 'o-', label='Full-val scorer EMA')
    for key, label in [('native_original', 'Native original'), ('native_ddc0_imi003', 'Native DDC=0 IMI=.03')]:
        ax.axhline(epochs[0][key]['means']['PDMS'], ls='--', label=label)
    ax.set(xlabel='Epoch', ylabel='Official closed-loop PDMS', title='18,179-frame validation; canonical candidate lookup')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(figdir / 'val_ema.png', dpi=170)
    plt.close(fig)
    best = read(train / 'best.json')
    text = ['## Stage 3正式训练与单次navtest终评', '',
        f'8 epoch已完成，按全量18,179帧val EMA PDMS选择epoch {best["epoch"]}（{best["val_ema_PDMS"]:.9f}）。仅此EMA权重执行全量12,146帧navtest一次终评；不根据navtest调整超参或回选raw权重。', '',
        '| 选轨方法 | PDMS | NC | DAC | EP | TTC | Comfort | DDC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, values in means.items():
        text.append('| ' + name + ' | ' + ' | '.join(f'{values[k]:.6f}' for k in ('PDMS', *METRICS[:6])) + ' |')
    text += ['', 'depth三条选轨及Oracle严格使用相同canonical候选；base为另一生成器，仅同token/log配对。DDC=0仅取消选轨中的DDC项，官方评分语义不变；旧公式对照保留corridor=.2。', '',
        f'新Scorer更改{result["changed_frames"]}/{len(tokens)}帧选择，回收depth原生到64-Oracle差距的{100*result["oracle_gap_recovered"]:.3f}%；选中ADE={result["selected_ADE_m"]:.6f}m，候选最小ADE={result["candidate_min_ADE_m"]:.6f}m。', '',
        '按log聚类有放回重采样5,000次，样本均值差及95%区间：', '']
    for name, value in differences.items():
        text.append(f'- 新Scorer − {name}: {value["delta"]:+.7f}，95% CI [{value["ci95"][0]:+.7f}, {value["ci95"][1]:+.7f}]。')
    text += ['', f'官方top-1独立复算覆盖12,146/12,146，七项分数对all64查表最大差={verified["max_table_error"]:.3e}，低于1e-6。保存选轨均为原canonical张量。', '',
        '单种子、单次正式终评；统计区间反映log采样波动，不覆盖训练种子方差。速度/转弯/静止切片及完整逐epoch数据见delivery.json。', '',
        '![完整val EMA曲线](../figure/e2e/navsim_depth_listwise_scorer/val_ema.png)', '']
    path = Path('reports/NAVSIM_DEPTH_LISTWISE_SCORER.md')
    previous = path.read_text().split('\n## Stage 3正式训练与单次navtest终评')[0].rstrip()
    path.write_text(previous + '\n\n' + '\n'.join(text))
    print(dict(best=best, comparison=means, paired_log_bootstrap=differences), flush=True)


if __name__ == '__main__':
    main()
