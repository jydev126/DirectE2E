"""Check the paired navtest scores and draw the V4 comparison in the experiment report."""
import csv
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, read
from env.e2e.summarize_v4_navtest import load_rows

ROOT = Path('eval_results/e2e/navsim_v4_kinematic/navtest')
OUT = ROOT/'epdms_epoch_8'
PRIOR = ROOT.parent.parent/'navsim_epdms_navtest'
V4 = 'v4_epoch_8'
LABEL = {V4:'V4 第 8 轮', 'base':'Base', 'depth':'Depth', 'v2a':'V2-A 历史对照',
         'v3':'V3-A 默认', 'v3_adapted':'V3-A 调权', 'listwise':'Depth + Listwise'}


def audit():
    summary = read(OUT/'summary.json')
    assert summary['table'] == digest(OUT/'summary.csv') and list(summary['methods']) == [V4]
    with (OUT/'summary.csv').open() as stream:
        totals = {r['model']:r for r in csv.DictReader(stream)}
    assert set(totals) == set(LABEL)
    with (ROOT/'epoch_8/top1.csv').open() as stream:
        pdms = list(csv.DictReader(stream))
    tokens = [r['token'] for r in pdms]
    assert len(set(tokens)) == len(tokens) == 12146
    speed = np.array([float(r['speed']) for r in pdms])
    assert np.isfinite(speed).all() and np.all(speed >= 0)
    rows = load_rows(OUT/(V4+'.csv'), tokens)
    for v1,v2 in zip(pdms, rows, strict=True):
        assert v1['log'] == v2['log_name'] and v1['selected'] == v2['selected']
        for a,b in [('PDMS','pdms_v1'), ('ADE','ade_m')]:
            assert abs(float(v1[a])-float(v2[b])) < 1e-12
    scores, contrast, components = {}, {}, {}
    logs = np.array([r['log_name'] for r in rows])
    assert len(set(logs)) == 136
    for name in LABEL:
        other = rows if name == V4 else load_rows(PRIOR/(name+'.csv'), tokens)
        assert all(a[k] == b[k] for a,b in zip(rows,other,strict=True)
                   for k in ('log_name','start_us','previous_token'))
        values = np.array([float(r['EPDMS']) for r in other])
        scores[name] = values
        assert abs(values.mean()-float(totals[name]['EPDMS'])) < 1e-12
        assert int((values==0).sum()) == int(totals[name]['zero_count'])
        if name == V4:
            continue
        delta = scores[V4]-values
        assert abs(delta.mean()-summary['paired_log_bootstrap'][V4+'-'+name]['mean']) < 1e-12
        contrast[name] = dict(recovered=int(((values==0)&(scores[V4]>0)).sum()),
                              new_zero=int(((values>0)&(scores[V4]==0)).sum()))
        if name == 'v3':
            for metric in ('EPDMS','NC','DAC','EC'):
                a,b = (np.array([float(row[metric] or 'nan') for row in data]) for data in (rows,other))
                valid = np.isfinite(a) & np.isfinite(b)
                assert valid.sum() == (10040 if metric=='EC' else 12146)
                both = {}
                for case,mask in [('recovered',(a>0)&(b==0)),('new_zero',(a==0)&(b>0)),
                                  ('both_positive',(a>0)&(b>0)),('both_zero',(a==0)&(b==0))]:
                    both[case] = dict(n=int(mask.sum()), gain=float((a-b)[mask].sum()/valid.sum()))
                assert sum(v['n'] for v in both.values()) == valid.sum()
                components[metric] = both
    slices = {}
    groups = np.digitize(speed,[.5,5,10])
    for i, key in enumerate(('<0.5','0.5–5','5–10','≥10')):
        mask = groups == i
        slices[key] = dict(frames=int(mask.sum()))
        for name in (V4,'v3'):
            values = scores[name][mask]
            slices[key][name] = dict(epdms=float(values.mean()), zero=int((values==0).sum()))
        delta = (scores[V4]-scores['v3'])[mask]
        group, idx = np.unique(logs[mask],return_inverse=True)
        sample = np.random.default_rng(0).integers(len(group), size=(5000,len(group)))
        boot = np.bincount(idx,weights=delta)[sample].sum(1)/np.bincount(idx)[sample].sum(1)
        slices[key].update(logs=len(group), delta=float(delta.mean()),
                           ci95=np.quantile(boot,[.025,.975]).tolist())
    prior_loss = read(PRIOR/'summary.json')['loss_breakdown']['v3']
    new_loss = summary['methods'][V4]['losses']
    gain = {k:prior_loss[k]-new_loss[k] for k in prior_loss}
    assert abs(sum(gain.values()) - (scores[V4]-scores['v3']).mean()) < 1e-12
    atomic_json(OUT/'diagnostics.json',dict(zero_transitions=contrast, speed_m_s=slices,
                gain_vs_v3=gain,transitions_vs_v3=components,seed=0,draws=5000,
                source=digest(__file__),summary=digest(OUT/'summary.json')))
    return totals, summary['paired_log_bootstrap']


def plot(totals, comparisons):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next(n for n in ('Droid Sans Fallback','Noto Sans CJK SC','Noto Sans CJK JP') if n in fonts)
    ink, muted, accent, grid = '#162F44','#52697B','#007C72','#DDE7ED'
    mpl.rcParams.update({'font.family':['DejaVu Sans',cn], 'font.size':11, 'text.color':ink,
                         'xtick.color':muted, 'xtick.major.size':0, 'axes.spines.top':False,
                         'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(13.6,5.5))
    fig.text(.034,.915,'NAVSIM   /   navtest     第 8 轮 V4 与六组固定选轨对照',fontsize=18,weight='bold')
    fig.text(.035,.847,'单阶段非反应式回放     ·     12,146 帧     ·     136 个日志     ·     两种评分均按百分制显示',color=muted)
    table = fig.add_axes([.035,.19,.53,.535])
    forest = fig.add_axes([.59,.19,.38,.535])
    order = [V4]+sorted((k for k in LABEL if k!=V4),key=lambda k:-float(totals[k]['EPDMS']))
    for ax in (table,forest):
        ax.set_ylim(6.5,-.5)
        ax.set_yticks([])
        ax.axhspan(-.5,.5,facecolor='#E4F5F2',zorder=-1)
        for i in range(6):
            ax.axhline(i+.5,color=grid,lw=.8)
    table.set_xlim(0,1)
    table.axis('off')
    columns = [.015,.436,.637,.81,.982]
    for j,(col,title) in enumerate(zip(columns,('模型与选轨','PDMS','EPDMS','零分帧','ADE (m)'))):
        table.text(col,1.05,title,transform=table.transAxes,ha='right' if j else 'left',weight='bold')
    forest.text(.48,1.05,'V4 减去该组的 EPDMS 分差与 95% 区间',transform=forest.transAxes,ha='center',weight='bold')
    forest.axvline(0,color=muted,lw=1)
    forest.grid(axis='x',color=grid,lw=.65)
    intervals = [np.array(r['ci95'])*100 for r in comparisons.values()]
    forest.set_xlim(min(-.45,min(r[0] for r in intervals)-.35),max(r[1] for r in intervals)+1.48)
    for i,key in enumerate(order):
        r = totals[key]
        data = [LABEL[key], f"{float(r['pdms_v1'])*100:.2f}",f"{float(r['EPDMS'])*100:.2f}",
                r['zero_count'], f"{float(r['ade_m']):.3f}"]
        for j,(col,label) in enumerate(zip(columns,data)):
            table.text(col,i,label,va='center',ha='right' if j else 'left',color=accent if i==0 else ink,
                       weight='bold' if j==2 or i==0 else 'normal')
        if not i:
            forest.text(.1,i,'第 8 轮 EMA  ·  按验证集 PDMS 选定',va='center',color=accent)
            continue
        paired = comparisons[V4+'-'+key]
        lo,hi = np.array(paired['ci95'])*100
        diff = paired['mean']*100
        color = accent if lo>0 else '#B0532E' if hi<0 else muted
        forest.plot([lo,hi],[i,i],lw=3,color=color,solid_capstyle='round')
        forest.plot(diff,i,marker='o',ms=8,color=color,markeredgecolor='white')
        forest.text(hi+.13,i,f'{diff:+.2f}',va='center',color=color,weight='bold')
    fig.text(.035,.05,'零分帧按 EPDMS 统计。区间按驾驶日志配对重采样 5,000 次，仅反映测试日志抽样波动。',color=muted,fontsize=10)
    path = Path('figure/e2e/navsim_epdms_navtest/v4_comparison.png')
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Audit requires Python assertions enabled')
    plot(*audit())
