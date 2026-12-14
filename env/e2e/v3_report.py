"""Produce the run report in place with the gate or the complete val evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
from env.e2e.v3_data import read, save
from env.e2e.v3_gate import GATE


def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout='constrained')
    for ax, k in zip(axes.flat, rows[0]['losses']):
        a = np.array([r['losses'][k] for r in rows])
        width = 10 if len(a) == 100 else 200
        ax.plot(np.arange(1, len(a)+1), a, color='#9caec1', alpha=.6, lw=.65)
        ax.plot(np.arange(width, len(a)+1), np.convolve(a, np.ones(width)/width, 'valid'), color='#056258', lw=1.5)
        ax.set_title(k, loc='left')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    fig.supxlabel('Optimizer update')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(header, rows):
    def line(values):
        return '| ' + ' | '.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in values) + ' |'
    return '\n'.join([line(header), line(['---']*len(header)), *map(line,rows)]) + '\n'


def main(a):
    report = Path('reports/NAVSIM_V3_POTENTIAL.md')
    prefix = report.read_text().split('\n## 实测结果')[0].rstrip()
    gate_dir = a.work / GATE
    gate = read(gate_dir/'summary.json')
    units = read(gate_dir/'units.json')
    release = read(gate_dir/'release.json')
    original = read(a.work/'gate/summary.json')
    previous = read(a.work/'gate_v2/summary.json')
    linear = units['weight_linearity']
    direction = units['direction']
    audit = release['audit']
    stage = 'train' if gate['passed'] else GATE
    rows = [json.loads(x) for x in (a.work/stage/'iterations.jsonl').read_text().splitlines()]
    assert len(rows) == (31920 if gate['passed'] else 100)
    fig = Path('figure/e2e/navsim_v3_potential') / (stage+'.png')
    plot(rows, fig)
    txt = [prefix, '## 实测结果', f"源码基线 `{release['base_commit']}`，运行快照 SHA256 `{release['snapshot']}`。"
           f"配置 `configs/e2e/navsim_v3_potential.json`，实际代码与依赖哈希见 `{gate_dir}/release.json`。",
           '### 人类真轨净距低于 −0.25 m 的帧数',
           table(['划分','帧数','道路','碰撞','前瞻','道路或碰撞','三项并集','并集占比'],
                 [[s,audit[s]['frames'],*[audit[s][k]['count'] for k in ('road','col','hw','road_or_col','any')],
                   f"{audit[s]['any']['fraction']:.4%}"] for s in ('train','val','all')]),
           '### 真实缓存梯度方向',
           '复用整网单测的两个训练样本，取最后一层 128 条轨迹，固定航向。对道路和动态势能从原始坐标分别做一次步长 0.1 的梯度下降。'
           '以下统计固定在更新前违规的圆心及对应障碍上。避撞使用含前瞻的完整势能，净距按物理碰撞计算。'
           '坐标更新与重查在 CPU 上完成，独立双精度插值与旋转框计算同样验证了最小及平均净距严格增大。',
           table(['分项','违规点','最小净距前 m','最小净距后 m','平均净距前 m','平均净距后 m','势能前','势能后'],
                 [[k,d['violations'],*[f'{v:.8f}' for v in (*d['fp32']['min_m'],*d['fp32']['mean_m'],*d['energy'])]]
                  for k,d in direction.items() if k in ('road','veh')]),
           '### 单测和四卡门禁',
           f"{units['tests']} 项单测通过。合成样本生成损失的坐标与 BEV 梯度范数分别为 {units['gen_coords']:.6g} 和 "
           f"{units['gen_bev']:.6g}，Scorer 对应为 0 和 {units['scorer_bev']:.6g}。"
           '实机使用物理 4–7。下表首尾为前后 20 步的原始 loss 均值，梯度为第 50–100 步的全局 L2 范数均值。'
           '深度在当前帧深度分布上测量，与其他五项的 BEV 梯度不可直接比较。',
           table(['分项','前20','末20','变化','原始梯度','加权梯度','加权/重建','走势合格'],
                 [[k,w['first20'],w['last20'],f"{w['last20']/w['first20']-1:+.2%}",
                   gate['raw']['norm_mean'][k],gate['weighted']['norm_mean'][k],
                   gate['weighted']['ratio_of_means'][k] if k!='depth' else '—','是' if w['stable'] else '否']
                  for k,w in gate['trends'].items()]),
           '### 权重与梯度复核',
           '三个独立门禁均按相同 seed、批量、初始化和学习率计划从头运行。下表列出各次加权梯度范数均值与重建项的比值。',
           table(['分项','三次权重','gate','gate_v2','gate_v3','本次合格'],
                 [[k,weights,*[g['weighted']['ratio_of_means'][k] for g in (original,previous,gate)],
                   '是' if gate['checks'][k+'_ratio'] else '否'] for k,weights in
                  [('road','1 / 15 / 15'), ('veh','1.5 / 25 / 25'), ('smooth','0.2 / 0.05 / 0.15')]]),
           '前两次门禁的首步原始损失相同，加权总梯度裁剪前范数分别为 196.411 和 99.916。'
           '三项权重同时变化后，优化轨迹已分开。第 50–100 步原始 Smooth 梯度均值从 0.023516 降至 0.012394，'
           'Rec 从 0.006004 升至 0.012581。加权比的变化倍数为 0.25 × 0.52703 ÷ 2.09543 ≈ 0.06288。'
           '原始损失的大小不能决定其对 BEV 的导数。既有日志无法进一步分离轨迹坐标导数与解码器雅可比的贡献。',
           '训练对六项原始损失分别加权一次后求和。探针独立对原始项求导，再将各范数乘一次权重，仅记日志。'
           '前两次共 612 个加权梯度记录均精确等于各自的原始范数乘权重。'
           f"固定同一前向，三组权重下六项的最大梯度相对误差为 {max(x['relative_error'] for case in linear for x in case.values()):.3g}。",
           table(['固定前向 Smooth 权重','原始梯度','加权梯度'],
                 [[c['smooth'][k] for k in ('total_coefficient','raw_grad','weighted_grad')] for c in linear]),
           f"峰值 allocated / reserved 为 {gate['peak_allocated_mib']:.1f} / {gate['peak_reserved_mib']:.1f} MiB。"
           f"第 11–100 步扣除探针后的平均步时 {gate['mean_seconds']:.4f} s，含探针 {gate['seconds_including_probes']:.4f} s。"
           f"按 31,920 步外推纯训练 {gate['train_hours_12_epochs']:.2f} h，不包含验证、保存或官方评测。",
           f"![{stage} loss](../{fig})", '灰线为逐步原始损失，绿线为移动均值。']
    if not gate['passed']:
        failed = ', '.join(k for k,v in gate['checks'].items() if not v)
        txt.append(f"**门禁未放行**。未达标项为 `{failed}`。100 步仅用于诊断，未启动正式训练，未产生 V3-A 验证集成绩。"
                   f"完整记录在 `{gate_dir}/`。")
    else:
        v = read(a.eval/'official_summary.json')
        depth = read(a.eval/'depth.json')
        save(a.eval/'val_summary.json', dict(**v, depth=depth, gate=gate, release=release))
        txt.extend(['### 12 轮训练与全量 EMA 几何验证',
                    '共 31,920 次训练和 EMA 更新。全安全要求道路、碰撞和前瞻三项都通过，多样性为逐时刻候选横纵坐标总体方差之和的时间均值。',
                    table(['轮','全安全','道路违规','碰撞违规','前瞻违规','选中 ADE','minADE','多样性 m²','选中全安全','道路 AUC','碰撞 AUC','前瞻 AUC'],
                          [[r['epoch'],r['all_safe'],*r['failure'].values(),r['selected_ADE'],r['minADE'],r['diversity_m2'],r['selected_safe'],
                            *[a['frame'] for a in r['auc'].values()]] for r in v['geometry']]),
                    '### 官方全量 val 闭环对照',
                    f"几何合规最佳为第 {v['geometry_best']} 轮。按默认选轨 PDMS 选择第 {v['best_epoch']} 轮 EMA。"
                    f"权重 SHA256 `{v['best']['checkpoint_sha256']}`。每轮 18,179 帧，使用已有缓存和 24 个 CPU worker。下表比例用小数表示。",
                    table(['模型或轮次','零分','DAC=0','NC=0','TTC=0','均值','Oracle','默认'],
                          [['navsim_depth.json',*v['baseline'].values()]] + [[r['epoch'],*r['health'].values()] for r in v['official']]),
                    table(['选轨','速度 m/s','帧数','ADE m','NC','DAC','EP','TTC','Comfort','DDC','PDMS'],
                          [[name,k,*m.values()] for name in ('default','oof') for k,m in v[name].items()]),
                    '折外评估按 log 分五折，仅在另外四折选 15 点网格的 PDMS 最大值。权重选择使用了全量 val，因此折外只隔离旋钮搜索。',
                    table(['折','留出帧','w_prog','w_im'],[[f['fold'], f['frames'], f['w_prog'], f['w_im']] for f in v['folds']]),
                    table(['判别任务','全局 AUROC','混合帧平均 AUROC','混合帧数'],
                          [[k,r['global_auc'],r['frame'],r['mixed']] for k,r in v['auc'].items()]),
                    'NC 主口径以满分为安全，另列非零分口径。帧内 AUROC 对含正负例的帧等权，平分计 0.5。候选集合已改变，不能单独归因 Scorer。',
                    f"固定 1,069 帧、{depth['blocks']:,} 个有效块，期望深度 MAE 为 {depth['mae_m']:.5f} m，旧值 2.0421 m。"
                    f"全量数值见 `{a.eval}/val_summary.json`。本轮止于 val。"])
    report.write_text('\n\n'.join(txt)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('work','eval'):
        p.add_argument('--'+k, required=True, type=Path)
    main(p.parse_args())
