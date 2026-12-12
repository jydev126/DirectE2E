"""Generate the final same-candidate depth comparison and paired base control."""
import argparse
import json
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
    audit_path = args.test / 'delivery_audit.json'
    audit = read(audit_path) if audit_path.exists() else None
    if audit is not None:
        if not audit['passed']:
            raise ValueError('Independent delivery audit failed')
        result['delivery_audit_sha256'] = digest(audit_path)
        result['slices'] = audit['slices']
        result['selection_outcomes'] = audit['selection_outcomes']
        result['fixed_order_PDMS_delta_accounting'] = audit['fixed_order_PDMS_delta_accounting']
        result['pipeline_timing'] = read(train / 'pipeline_status.json')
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
    iterations = [json.loads(line) for line in (train / 'iterations.jsonl').read_text().splitlines()]
    x = np.array([r['update'] for r in iterations]) / 2659
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, key in zip(axes, ('sub', 'rank', 'im')):
        values = np.array([r['losses'][key] for r in iterations])
        ax.plot(x, values, alpha=.14, lw=.4)
        ax.plot(x[99:], np.convolve(values, np.ones(100)/100, 'valid'), lw=1.4, label='100-update mean')
        ax.set(xlabel='Epoch', ylabel='L_' + key, xlim=(0, 8))
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(figdir / 'training_losses.png', dpi=170)
    plt.close(fig)
    best = read(train / 'best.json')
    text = ['## Stage 3正式训练与单次navtest终评', '',
        f'8 epoch已完成，按全量18,179帧val EMA PDMS选择epoch {best["epoch"]}（{best["val_ema_PDMS"]:.9f}）。仅此EMA权重执行全量12,146帧navtest一次终评；不根据navtest调整超参或回选raw权重。', '',
        '| 选轨方法 | PDMS | NC | DAC | EP | TTC | Comfort | DDC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, values in means.items():
        text.append('| ' + name + ' | ' + ' | '.join(f'{values[k]:.6f}' for k in ('PDMS', *METRICS[:6])) + ' |')
    native_gap = means['depth_64_oracle']['PDMS'] - means['depth_native_original']['PDMS']
    new_gap = means['depth_64_oracle']['PDMS'] - means['listwise_ema']['PDMS']
    text += ['', 'depth三条选轨及Oracle严格使用相同canonical候选；base为另一生成器，仅同token/log配对。DDC=0仅取消选轨中的DDC项，官方评分语义不变；旧公式对照保留corridor=.2。', '',
        f'Oracle−Selected断层由{100*native_gap:.4f}分变为{100*new_gap:.4f}分，缩减{100*(native_gap-new_gap):+.4f}分（PDMS×100）。', '',
        f'新Scorer更改{result["changed_frames"]}/{len(tokens)}帧选择，回收depth原生到64-Oracle差距的{100*result["oracle_gap_recovered"]:.3f}%；选中ADE由原生{result["native_ADE_m"]:.6f}m升至{result["selected_ADE_m"]:.6f}m，候选最小ADE={result["candidate_min_ADE_m"]:.6f}m。即PDMS小幅均值收益伴随更大的专家轨迹偏离，不能解释为整体规划质量全面改善。', '',
        '按log聚类有放回重采样5,000次，样本均值差及95%区间：', '']
    for name, value in differences.items():
        text.append(f'- 新Scorer − {name}: {value["delta"]:+.7f}，95% CI [{value["ci95"][0]:+.7f}, {value["ci95"][1]:+.7f}]。')
    text += ['', f'官方top-1独立复算覆盖12,146/12,146，七项分数对all64查表最大差={verified["max_table_error"]:.3e}，低于1e-6。保存选轨均为原canonical张量。', '',
        '单种子、单次正式终评；统计区间反映log采样波动，不覆盖训练种子方差。速度/转弯/静止切片及完整逐epoch数据见delivery.json。', '',
        '![完整val EMA曲线](../figure/e2e/navsim_depth_listwise_scorer/val_ema.png)', '']
    if audit is not None:
        text += ['### 全量验证与训练实测', '',
            '| epoch | updates | val EMA PDMS | L_sub均值 | L_rank均值 | L_im均值 | train步耗时合计/min | val墙钟/min |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for i, row in enumerate(epochs):
            loss = audit['train_loss_means_each_epoch'][i]
            text.append(f'| {i+1} | {row["update"]} | {row["scorer"]["means"]["PDMS"]:.9f} | {loss["sub"]:.6f} | {loss["rank"]:.6f} | {loss["im"]:.6f} | {audit["train_step_time_sum_each_epoch"][i]/60:.2f} | {audit["val_wall_seconds_each_epoch"][i]/60:.2f} |')
        text += ['', f'训练+逐轮验证实测{audit["train_and_val_wall_seconds"]/3600:.4f}小时（rank计时，启动单独计）；峰值allocated={audit["max_peak_allocated_bytes"]/2**30:.4f}GiB/卡。未改变500步warmup、8epoch cosine、AdamW lr=1e-4/wd=.01、clip=5或EMA decay=.999。', '',
            '![全量训练loss曲线](../figure/e2e/navsim_depth_listwise_scorer/training_losses.png)', '',
            '### 速度、转弯与静止切片', '',
            '速度按输入自车速度范数分段；转弯按原生canonical候选4s末点|yaw|≥0.2rad划分，不是实测方向盘转角。两组切片分别覆盖全部帧，彼此有交叉。改善/变差以逐帧PDMS差绝对值>1e-6计数。', '',
            '| 切片 | 帧数 | 原生PDMS | 新Scorer PDMS | 差值/百分点 | 改善 | 变差 | 持平 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        names = dict(stationary='静止 <0.5m/s', slow='0.5–5m/s', medium='5–10m/s', fast='≥10m/s', straight='末点yaw <0.2rad', turning='末点yaw ≥0.2rad')
        for key, row in audit['slices'].items():
            text.append(f'| {names[key]} | {row["samples"]} | {row["native_means"]["PDMS"]:.6f} | {row["scorer_means"]["PDMS"]:.6f} | {100*row["delta_PDMS"]:+.4f} | {row["better"]} | {row["worse"]} | {row["tied"]} |')
        outcome = audit['selection_outcomes']
        text += ['', f'全量相对原生：更换候选{outcome["changed"]}帧，PDMS改善{outcome["better"]}帧、下降{outcome["worse"]}帧、持平{outcome["tied"]}帧。', '',
            '按固定NC→DAC→EP/TTC/Comfort的惩罚展开式，对PDMS均值差作加法核算（含前项条件化，不是独立因果贡献）：', '',
            '| 项 | 对总差值贡献/百分点 |', '|---|---:|']
        text += [f'| {k} | {100*v:+.5f} |' for k, v in audit['fixed_order_PDMS_delta_accounting'].items()]
        text += ['', '### 独立交付审计', '',
            f'全部8轮val各18,179帧的token、索引及七项查表均值重算通过（最大差{audit["max_val_lookup_mean_error"]:.3e}）；train/val/navtest在token及log上均零交集。best EMA与epoch {best["epoch"]}保存的EMA逐张量一致，update/EMA counter={best["update"]}，其SHA与navtest前锁定记录一致。', '',
            f'四卡全程冻结state SHA一致、设备节点仅4–7。官方top-1的12,146条选中轨与原canonical逐字节一致，七项评分最大差{audit["official_max_error"]:.3e}。保存score的argmax与选轨100%一致；独立float64重算S最大差{audit["independent_float64_S_max_error"]:.3e}，高精度argmax近tie差异{audit["independent_float64_argmax_ties"]}帧，最坏score regret={audit["independent_float64_S_worst_regret"]:.3e}。', '',
            '[独立审计清单与SHA](../eval_results/e2e/navsim_depth_listwise_scorer/navtest/delivery_audit.json)；[完整数值交付](../eval_results/e2e/navsim_depth_listwise_scorer/navtest/delivery.json)。', '']
    path = Path('reports/NAVSIM_DEPTH_LISTWISE_SCORER.md')
    previous = path.read_text().split('\n## Stage 3正式训练与单次navtest终评')[0].rstrip()
    paragraphs = previous.split('\n\n')
    for i, paragraph in enumerate(paragraphs):
        if paragraph.startswith('研究问题是：'):
            ci = differences['depth_native_original']['ci95']
            paragraphs[i] = (f'研究问题是：冻结navsim_depth epoch8 EMA视觉/时序/64候选，仅训练官方闭环监督的3.666M Listwise Scorer，能回收多少选轨断层。Stage 1–3均已完成；Stage 2全部门控通过后按用户授权自动训练8epoch，并仅按全量val EMA选出epoch {best["epoch"]}，执行一次全量navtest。'
                f'最终PDMS={means["listwise_ema"]["PDMS"]:.9f}，比depth原生高{100*differences["depth_native_original"]["delta"]:.4f}个百分点，回收Oracle断层的{100*result["oracle_gap_recovered"]:.2f}%；95% log-bootstrap差值区间为[{100*ci[0]:+.4f}, {100*ci[1]:+.4f}]个百分点，跨零，尚未证实稳定提升。EP改善伴随NC/TTC下降；本轮只取得有限均值收益，未解决大部分选轨断层。')
        elif paragraph.startswith('首10步不计稳态：'):
            paragraphs[i] = ('首10步不计稳态：跨rank最大step耗时mean/P50/P95=1.327664/1.378883/2.000983s；扣除逐loss梯度诊断的对应均值=1.275395s，即25.0903帧/s。全量正式耗时见Stage 3实测表。训练按seed0每epoch重排，每epoch 2659次update，drop最后不完整global batch（使用85088/85109帧）；val不填充、不漏尾、不重复。')
        elif paragraph.startswith('实测整轮val（含额外原生头）'):
            paragraphs[i] = 'Stage 2双基线整轮val墙钟607.58s，纯查表每rank累计仅0.086–0.099s；该轮含旧原生头补算，正式每epoch的Scorer验证耗时见下文实测，不把查表耗时当作整轮前向耗时。'
        elif paragraph.startswith('Stage 3工作目录：'):
            paragraphs[i] = 'Stage 3工作目录为work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/，TensorBoard为tb/子目录。正式训练及终评代码快照7b38d93；全部8epoch、单次navtest和官方top-1复算均完成。未启动额外训练、超参搜索或第二次测试选优；当前生产原生默认配置保持不变。'
    previous = '\n\n'.join(paragraphs)
    if audit is not None:
        timing = read(train / 'pipeline_status.json')
        seconds = timing['finished_unix'] - timing['started_unix']
        train_seconds = timing['training_finished_unix'] - timing['started_unix']
        infer_seconds = timing['inference_finished_unix'] - timing['training_finished_unix']
        text += [f'全流水线实测{seconds/3600:.4f}小时：训练及逐轮验证（含启动）{train_seconds/3600:.4f}小时，navtest推理进程{infer_seconds:.2f}s，独立官方复算{verified["seconds"]:.2f}s。状态complete；后续只读审计与文档整理不计入这段模型流水线耗时。', '']
    text += ['交付入口：[锁定配置](../configs/e2e/navsim_depth_listwise_scorer.json)、[最优Scorer checkpoint](../work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/best_ema.pth)（加载ema键，冻结底座复用原depth epoch8 EMA）、[独立审计程序](../env/e2e/audit_navsim_listwise_stage3.py)。', '']
    path.write_text(previous + '\n\n' + '\n'.join(text))
    print(dict(best=best, comparison=means, paired_log_bootstrap=differences), flush=True)


if __name__ == '__main__':
    main()
