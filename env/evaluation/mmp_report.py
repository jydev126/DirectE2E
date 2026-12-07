"""Render measured Step 5 artifacts into the existing experiment report."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);a=p.parse_args()
    result=json.loads((a.eval/'scores/summary.json').read_text());attribution=json.loads((a.eval/'attribution/summary.json').read_text())
    probes={name:json.loads((a.eval/f'probe_{name}/summary.json').read_text()) for name in ['final','initial']}
    provenance=json.loads((a.run/'train/provenance.json').read_text())
    log=[json.loads(x) for x in (a.run/'train/rank0.jsonl').open()]
    assert len(log)==10548 and log[-1]['step']==10548 and len(attribution['rows'])==24
    lines=['## Step 5 定点修复后正式训练与验收','',
           '无 BEV 语义监督头（仍使用 nuImages 2D 预训练及规划级未来框/道路约束）。当前帧 + 4 帧 detached 历史（400→80）。网络前向纯视觉 + Command；离线评测管线加载点云/GT 用于深度评测与 Command 派生。',
           '',f"源码 commit `{provenance['snapshot']['commit']}`，source tar SHA256 `{provenance['snapshot']['archive_sha256']}`。4×8、seed=0、FP32/TF32、w_depth=0.5、nuImages 318 项初始化；10,548 次更新连续 EMA，未恢复或重置。",
           '', '本次只执行两项定点验证，没有重跑五门禁、权重校准或训练 SDF/OBB。现有伪 GT 剔除 387 条（193 帧）矩形越界条目。修复前 3,780 步训练主动停止，未用于下列结果。',
           '', '训练末 100 步预测/GT 总距离比：%.6f。'% (sum(x['pred_distance'] for x in log[-100:])/sum(x['gt_distance'] for x in log[-100:])),
           '', '验证 6,019 帧；主指标与配对干预均为 5,119 完整未来帧。CR/CCR 沿用仓库原生口径；PDMS3 是未校准的 3 s 开环 proxy，不是官方 PDMS。',
           '', '| 条件 | L2 (m) | CR (%) | CCR (%) | PDMS3 (%) | 总距离比 | 相对 normal 轨迹偏移 (m) |', '|---|---:|---:|---:|---:|---:|---:|']
    for name,s in result['conditions'].items():lines.append(f"| {name} | {s['L2']:.6f} | {s['CR']:.6f} | {s['CCR']:.6f} | {s['PDMS3']:.6f} | {s['progress']['total_distance_ratio']:.6f} | {s['trajectory_shift']:.6f} |")
    d=result['depth'];lines+=['',f"深度：MAE {d['MAE']:.6f} m，RMSE {d['RMSE']:.6f} m，AbsRel {d['AbsRel']:.6f}；有效像素 {d['count']}。深度采用 118 桶期望值，每个 16×16 块取最近有效稀疏深度。",'', '分组进度（移动 D_gt>2 m；静止 D_gt<=2 m）：','', '| 条件 | 移动样本 | 移动平均比 | 静止样本 | 静止预测累计距离 (m) | 静止末点位移 (m) |','|---|---:|---:|---:|---:|---:|']
    for name,s in result['conditions'].items():
        v=s['progress'];lines.append(f"| {name} | {v['moving_n']} | {v['moving_ratio_mean']:.6f} | {v['stationary_n']} | {v['stationary_mean_pred_distance']:.6f} | {v['stationary_mean_pred_endpoint_displacement']:.6f} |")
        lines.append('') if False else None
    lines+=['', '移动进度比分布（p0/p10/p25/p50/p75/p90/p100）：']
    for name,s in result['conditions'].items():lines+=['',f"- {name}: "+', '.join(f'{v:.4f}' for v in s['progress']['moving_ratio_quantiles'].values())]
    m=result['multimodal'];lines+=['',f"32 提案 minADE={m['minADE']:.6f} m，minFDE={m['minFDE']:.6f} m，平均安全比例={m['safe_proposal_fraction']:.6f}，道路全覆盖提案比例={m['known_road_proposal_fraction']:.6f}。未知覆盖不计为安全；在线碰撞不免责静止/低速。",'', '固定危险切片，阈值均在正式评测前锁定：']
    for name,s in result['slices'].items():lines+=['',f"- {name}: {s['definition']}"]
    lines+=['','| 切片 | n | L2 | CR (%) | CCR (%) | PDMS3 (%) | 总距离比 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,s in result['slices'].items():
        v=s['conditions']['normal']; lines.append(f"| {name} | {v['n']} | {v['L2']} | {v['CR']} | {v['CCR']} | {v['PDMS3']} | {v['progress']['total_distance_ratio']} |")
    lines+=['','切片两两交集计数（对角线为样本数）：','','| | '+' | '.join(result['overlap'])+' |','|---|'+'---:|'*4]
    for name,row in result['overlap'].items():lines.append('| '+name+' | '+' | '.join(str(x) for x in row.values())+' |')
    lines+=['','切片重叠数分布：'+json.dumps(result['overlap_cardinality']), '', '24 帧归因（同一固定色标，CAM_FRONT 原图；数值为各样本平均）：', '', '| 轴 | raw sum | raw q99 | raw max | Top-5% 删除偏移 (m) | 随机 5% 删除偏移 (m) |', '|---|---:|---:|---:|---:|---:|']
    for axis in range(2):
        means={k:np.mean([r['axes'][axis][k] for r in attribution['rows']]) for k in ['raw_sum','raw_q99','raw_max','top5_delta','random5_delta']}
        lines.append('| '+['x','y'][axis]+' | '+' | '.join(f'{v:.6g}' for v in means.values())+' |')
    lines+=['','| 冻结 BEV 探针 | Vehicle IoU | Drivable IoU |','|---|---:|---:|']
    for name,v in probes.items():lines.append(f"| {name} | {v['vehicle_iou']:.6f} | {v['drivable_iou']:.6f} |")
    lines+=['','两组使用同一新模型结构与相同随机种子，1×1 Conv(256→2)、514 参数、Adam 1e-3，仅训探针 2 epoch；完整训练集 28,130、验证集 6,019，主干 eval/no_grad/frozen。初始对照仅加载相同 318 项 nuImages backbone。',
            '', '证据边界：单种子、log-replay、GT 派生 Command、有限缓存覆盖；探针仅量化可线性解码信息，不以跨阶段梯度大小作非受控因果断言。',
            '', f'完整数值与逐帧数据：`{a.eval}`；训练、快照与硬止损日志：`{a.run}`。', '']
    report=Path('reports/BEVPLANNER_SIMPLE_UPGRADE.md');text=report.read_text();marker='## Step 5 定点修复后正式训练与验收'
    text=text.split(marker)[0].rstrip()+'\n\n'+'\n'.join(lines);report.write_text(text)
    (a.eval/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
