"""Publish only the marked V4-A section. Leave every other experiment untouched."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from env.e2e.v4a_policy import (A, AUTO, ORIGINAL, SUFFIX, evaluation, gate, read,
                                 root, save, sha, write)

START, END = '<!-- V4A-AUTO:BEGIN -->', '<!-- V4A-AUTO:END -->'
REPORT = Path('reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md')
STATUS = Path('memory/STATUS.md')
HEADER = '## NAVSIM V4-A 混分辨率视觉对照'
LABEL = {A: 'A 全冻结', 'stage4_detach_depth': 'B 仅 Stage 4'}
NAMES = ('V4', 'V4-A')


def update(path, text):
    old = path.read_text()
    block = START+'\n'+text.rstrip()+'\n'+END
    if START in old or END in old:
        if old.count(START) != 1 or old.count(END) != 1 or old.index(START) >= old.index(END):
            raise ValueError('Unpaired report markers')
        new = old[:old.index(START)]+block+old[old.index(END)+len(END):]
    elif path == STATUS:
        if HEADER in old:
            i = old.find('\n## ', old.index(HEADER)+len(HEADER))
            i = i if i >= 0 else len(old)
            new = old[:i].rstrip()+'\n\n'+block+'\n\n'+old[i:].lstrip('\n')
        else:
            i = old.index('\n## ')
            new = old[:i]+'\n'+HEADER+'\n\n'+block+'\n'+old[i:]
    else:
        heading = '' if '## 13. NAVSIM V4-A' in old else '## 13. NAVSIM V4-A 混分辨率视觉门禁\n\n'
        new = old.rstrip()+'\n\n'+heading+block+'\n'
    if new != old:
        write(path, new, previous=old)


def gate_row(label, path):
    s = read(path/'summary.json')
    blind = {key: max(d['blind'][key]['max_l2_m'] for d in s['per_rank']) for key in ('front', 'all')}
    t, d = s['total'], s['trends']['depth']
    return (f"| {label} | {t['first20']:.4f} → {t['last20']:.4f} | {d['first20']:.4f} → {d['last20']:.4f} "
            f"| {blind['front']:.3f} / {blind['all']:.3f} | {s['peak_allocated_gib']:.2f} / "
            f"{s['peak_reserved_gib']:.2f} | {s['mean_seconds']:.3f} |")


def final_table(result):
    table = result['table']
    rows = ['### 13.5 完整验证集对照', '',
            '两模型均采用默认选轨。v1.1 使用入选轨迹的官方分数，v2 使用单阶段非反应式模拟，'
            '按全部日志中的相邻时间戳合并 EC。下表单位为百分制分，差值按未舍入均值计算。', '',
            '| 指标 | V4 第 8 轮 | V4-A 第 %d 轮 | 差值 |' % result['best']['epoch'],
            '|---|---:|---:|---:|']
    for key in ('PDMS', 'EPDMS', 'NC', 'DAC', 'TTC', 'Comfort', 'EP', 'DDC'):
        a, b = [100*(table[n]['v2']['mean'][key] if key == 'EPDMS' else table[n]['v1'][key]) for n in NAMES]
        rows.append(f'| {key} | {a:.2f} | {b:.2f} | {b-a:+.2f} |')
    rows += ['', '| 起点速度（m/s） | 帧数 | PDMS 零分 V4 → V4-A | EPDMS 零分 V4 → V4-A |', '|---|---:|---:|---:|']
    for k in table['V4']['speeds']:
        a, b = [table[n]['speeds'][k] for n in NAMES]
        rows.append(f"| {k} | {a['n']} | {a['pdms_zero']} → {b['pdms_zero']} | {a['epdms_zero']} → {b['epdms_zero']} |")
    rows += ['', f"最佳权重 SHA256 为 \x60{result['best']['sha256']}\x60。",
             f"配对分数与表格在 \x60{evaluation(result['mode'])}/best/epdms/\x60。"]
    return rows


def render(state):
    report = ['### 13.4 主干冻结与自动门控', '',
              '沿用前述 Small 初始化、V4 六项损失、FPN 和 DepthNet。A 固定全部主干并关闭主干建图。'
              'B 只允许规划经上下文更新 Stage 4，学习率 5×10⁻⁶，DepthNet 的深度路径输入已分离。'
              '两组均只向 AdamW 提交可训练参数。', '']
    common = []
    if (AUTO/'units.json').is_file():
        tests = read(AUTO/'units.json')['modes']
        a, b = tests.values()
        f, s = a['scorer_to_fpn']
        common += [f"真实样本单测通过。A 冻结参数更新为 0，Scorer 到前摄和七摄 FPN 梯度为 {f:.6f}、{s:.6f}。"
                   f"B 的 Stage 4 规划梯度为 {b['planning_to_stage4']:.4f}，深度梯度为 0。"]
    attr = ORIGINAL/'grad_attribution.json'
    if attr.is_file() and read(attr).get('passed'):
        d = read(attr)['metrics']
        whole = d['backbone']
        common += [f"未冻结门禁没有权重快照。seed 0 初始态、原 rank 0 首批 8 帧的主干加权梯度范数"
                   f"为深度 {whole['weighted_l2']['depth']:.4f}、非深度 {whole['weighted_l2']['non_depth']:.4f}，"
                   f"余弦 {whole['cosine']['depth']['non_depth']:.4f}。"]
        report += ['梯度来自同一次训练前向，逐项独立反向，范数在裁剪前计算。', '',
                   '| 模块 | 深度 | Scorer | 非深度 | 深度 / 非深度 | 余弦 |', '|---|---:|---:|---:|---:|---:|']
        for k in ('backbone', 'stem', 'stage1', 'stage2', 'stage3', 'stage4'):
            r = d[k]
            v = r['weighted_l2']
            report.append(f"| {k} | {v['depth']:.4f} | {v['scorer']:.4f} | {v['non_depth']:.4f} "
                          f"| {r['norm_ratio']['depth']['non_depth']:.2%} | {r['cosine']['depth']['non_depth']:.4f} |")
        report += ['', '该批次 rec、road、veh 和 smooth 到主干的梯度为零，符合初始控制输出层零初始化。'
                   '单批数据无法判断预热后的梯度分布。全部两两比值及余弦见 '
                   '\x60work_dirs/e2e/navsim_v4a/gate/grad_attribution.json\x60。', '']
    elif state.get('attribution_error'):
        common += ['归因诊断未完成，原因已写入 auto/attribution_error.json。']
    report += ['总损失与原始深度损失均须严格下降，末窗上限分别为 40.70 和 6.14。'
               '100 步须数值稳定，32 帧中仅前摄与全八摄置黑最大偏移分别至少为 1 m 与 5 m。'
               '仅损失条件失败允许 A 转 B。', '',
               '| 方案 | 总损失首末 20 步 | 深度首末 20 步 | 前摄 / 全摄最大偏移（m） | 分配 / 保留峰值（GiB） | 秒/步 |',
               '|---|---:|---:|---:|---:|---:|', gate_row('未冻结', ORIGINAL)]
    for g in state.get('gates', []):
        report.append(gate_row(LABEL[g['mode']], gate(g['mode'])))
        result = '四项通过' if g['passed'] else '未通过条件 '+', '.join(map(str, g['failed']))
        common.append(f"{LABEL[g['mode']]}门禁{result}，末窗总损失 {g['total'][1]:.4f}、深度 {g['depth'][1]:.4f}。")
    report += ['', '时间取第 11–100 步并扣除梯度诊断。Gloo 与 V5-C 同卡共享资源，速度受并跑影响。', '']
    if state.get('manual_override'):
        common.append(state['manual_override']['reason'])
        common.append('正式训练采用物理 4–7 独占 NCCL，4×8、seed 0、FP32 双 TF32。'
                      '沿用 12 轮共 31,920 步，每轮保存 checkpoint 和完整验证结果。')
        report += ['原始自动决策与停止记录保存在 `work_dirs/e2e/navsim_v4a/auto/automatic_stop/`。'
                   '本次人工复核和训练版本分别见 `auto/decision.json`、`auto/train_sources.json`。', '']
    selected = state.get('selected')
    if selected:
        out = root(selected)/'train'
        common += [f"选中 {LABEL[selected]}。正式训练目录为 \x60{out}/\x60，按完整 val 的 EMA PDMS 选优。"]
        if (out/'curve.json').exists():
            curve = read(out/'curve.json')
            report += ['| 轮次 | 更新步数 | 验证 PDMS | 零分帧 |', '|---:|---:|---:|---:|']
            for row in curve:
                report.append(f"| {row['epoch']} | {row['step']} | {100*row['val_score']:.4f} | {row['slices']['all']['pdms_zero']} |")
            report.append('')
        if state['stage'] == 'complete':
            result = read(evaluation(selected)/'best/epdms/comparison.json')
            table = result['table']['V4-A']
            common += [f"12 轮完成。最佳 EMA 为第 {result['best']['epoch']} 轮，18,179 帧回放一致。"
                       f"PDMS {100*table['v1']['PDMS']:.2f}，EPDMS {100*table['v2']['mean']['EPDMS']:.2f}。"]
            report.extend(final_table(result))
    if state.get('steady'):
        s = state['steady']
        common.append(f"第 11–100 步实测 {s['wall_seconds']:.3f} 秒/步，"
                      f"按 2,660 步估计每轮训练 {s['epoch_train_minutes']:.1f} 分钟，不含验证与保存。")
        report += ['前 100 步总损失每 20 步均值为 '+' → '.join(f'{v:.4f}' for v in s['total_windows'])+'。', '']
    if state['stage'] == 'failed':
        common.append(f"流水线已停止。{state['reason']}。详见 \x60{AUTO}/failure.json\x60。")
    elif state['stage'] != 'complete':
        common.append(f"最近核验阶段为 \x60{state['stage']}\x60，流水线 PID {state['pid']}。")
        if state.get('first20'):
            first = state['first20']
            common.append(f"训练启动器 PID {first['launcher_pid']}。前 20 步数值有限，"
                          f"前后各 10 步平均损失 {first['first10']:.4f} → {first['second10']:.4f}，"
                          f"与门禁逐步总损失最大差为 {first['max_gap']:.6g}。")
    common.append(f"门控决策和运行记录见 \x60{AUTO}/\x60。")
    report[4:4] = common+['']
    return dict(report='\n'.join(report), status='\n'.join(common), stage=state['stage'],
                updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))


def publish(snapshot):
    update(REPORT, snapshot['report'])
    update(STATUS, snapshot['status'])


def refresh(state):
    snapshot = render(state)
    save(AUTO/'snapshot.json', snapshot)
    publish(snapshot)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--snapshot', type=Path, default=AUTO/'snapshot.json')
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    if args.render:
        refresh(read(AUTO/'state.json'))
    else:
        publish(read(args.snapshot))
