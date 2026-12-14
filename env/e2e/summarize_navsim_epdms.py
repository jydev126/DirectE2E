"""Audit the whole one-stage navtest export independently from the simulator. Only NumPy required."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, identity, read

NAMES = ('NC', 'DAC', 'DDC', 'TLC', 'EP', 'TTC', 'LK', 'HC', 'EC', 'EPDMS')


def audit_sources(out, cache, devkit):
    protocol = read(out/'protocol.json')
    manifest = read(out/'frozen.json')
    sources = read(cache/'identity.json')
    assert identity(sources) == protocol['cache'] == read(cache/'plan.json')['binding']
    assert digest(out/'predictions.npz') == protocol['predictions'] == manifest['predictions_sha256']
    assert digest(out/'frozen.json') == protocol['frozen']
    assert digest(Path(__file__).with_name('navsim_epdms.py')) == protocol['source']
    assert digest(Path(__file__).with_name('navsim_epdms_cache.py')) == sources['processor']
    assert read(out/'inputs.json') == manifest['input']
    assert all(digest(devkit/'navsim'/f) == sha for f,sha in sources['navsim'].items())
    input_code = Path(__file__).with_name('navsim_epdms_inputs.py')
    assert [v for k,v in manifest['sha256'].items() if k.endswith('/'+input_code.name)] == [digest(input_code)]
    for p, sha in manifest['sha256'].items():
        if Path(p).is_file():
            assert digest(p) == sha, p
    with np.load(out/'predictions.npz') as raw:
        pred = dict(raw)
    split = devkit/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    tokens = re.findall(r"'([a-f0-9]{16})'", split.read_text())
    assert len(tokens) == len(set(tokens)) == len(pred['tokens']) == 12146
    assert set(tokens) == set(pred['tokens'])
    assert len(set(pred['logs'])) == 136 and set(pred['logs']) == set(sources['raw'])
    assert pred['methods'].tolist() == manifest['methods'] == protocol['methods']
    assert pred['poses'].shape == (12146,len(pred['methods']),8,3) and np.isfinite(pred['poses']).all()
    np.testing.assert_allclose(pred['pdms'].mean(0),manifest['v1'],rtol=0,atol=1e-12)
    assert read(out/'probe.json')['passed'] and read(out/'probe.json')['binding'] == identity(protocol)
    return pred, manifest, protocol


def check_rows(rows, ref, j):
    times = [int(row['start_us']) for row in rows]
    tokens = [row['token'] for row in rows]
    logs = [row['log_name'] for row in rows]
    np.testing.assert_array_equal(tokens, ref['tokens'])
    np.testing.assert_array_equal(logs, ref['logs'])
    np.testing.assert_array_equal([int(row['selected']) for row in rows],ref['selected'][:,j])
    for key, src in [('ade_m','ade'),('pdms_v1','pdms')]:
        np.testing.assert_allclose([float(row[key]) for row in rows],ref[src][:,j],rtol=0,atol=1e-12)
    assert all(row['valid'] == 'True' for row in rows)
    # Reconstruct temporal pairs from integer microseconds, with no dependency on file order.
    last = {}
    previous = [''] * len(rows)
    for i in sorted(range(len(rows)),key=lambda k:(logs[k],times[k])):
        k = last.get(logs[i])
        if k is not None:
            assert times[i] > times[k]
            if times[i] - times[k] <= 550000:
                previous[i] = tokens[k]
        last[logs[i]] = i
    assert previous == [row['previous_token'] for row in rows]
    paired = np.array([bool(t) for t in previous])
    assert paired.any() and not paired.all()
    assert all((r['EC'] != '') == bool(ok) for r,ok in zip(rows,paired))
    metrics = np.array([[float(row[key] or 'nan') for key in NAMES] for row in rows])
    assert np.isnan(metrics).sum() == (~paired).sum()
    assert np.isfinite(metrics[paired]).all() and np.nanmin(metrics) >= 0 and np.nanmax(metrics) <= 1+1e-12
    for i, name in enumerate(NAMES[:9]):
        if name == 'EP':
            continue
        allowed = [0, .5, 1] if name in ('NC','DDC') else [0,1]
        assert np.isin(metrics[paired if name == 'EC' else slice(None),i],allowed).all(),name
    # Decompose 1 - EPDMS into multiplier loss and five weighted shortfalls.
    mult = np.prod(metrics[:,:4],axis=1)
    w = np.tile([5.,5.,2.,2.,2.], (len(rows),1))
    w[~paired,4] = 0
    deficit = mult[:,None] * w * (1-np.nan_to_num(metrics[:,4:9])) / w.sum(1,keepdims=True)
    breakdown = np.column_stack([1-mult,deficit])
    err = float(np.abs(1-breakdown.sum(1)-metrics[:,-1]).max())
    assert err < 1e-12
    losses = dict(zip(['multipliers',*NAMES[4:9]],breakdown.mean(0).tolist()))
    summary = dict(zip(NAMES,np.nanmean(metrics,axis=0).tolist()))
    summary.update(zero_count=int((metrics[:,-1]==0).sum()), zero_rate=float((metrics[:,-1]==0).mean()),
                   pdms_v1=float(ref['pdms'][:,j].mean()),ade_m=float(ref['ade'][:,j].mean()),
                   ec_pairs=int(paired.sum()),max_error=err)
    return metrics, summary, losses, times


def summarize(out, cache, devkit):
    if not __debug__:
        raise RuntimeError('Audit requires Python assertions enabled')
    pred, frozen, protocol = audit_sources(out,cache,devkit)
    audit = read(out/'verified.json')
    completed = read(cache/'completed.json')
    assert completed['binding'] == protocol['cache'] and audit['binding'] == identity(protocol)
    assert completed['samples'] == audit['frames'] == 12146 and completed['logs'] == audit['logs'] == 136
    methods = pred['methods'].tolist()
    expected_calls = sum(len({p.tobytes() for p in poses}) for poses in pred['poses'])
    assert audit['pdm_calls'] == expected_calls
    stats, results, losses, records = {}, {}, {}, []
    for j, key in enumerate(methods):
        path = out/(key+'.csv')
        source = audit['results'][key]
        assert source['sha256'] == digest(path)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 12146
        by_token = {row['token']:row for row in rows}
        rows = [by_token[t] for t in pred['tokens']]
        data, summary, decomp, t = check_rows(rows,pred,j)
        if j:
            assert times == t
        times = t
        assert summary['zero_count'] == source['zeros'] and summary['ec_pairs'] == source['pairs']
        assert all(abs(source['mean'][k]-summary[k]) < 1e-12 for k in NAMES)
        model = 'v3' if key=='v3_adapted' else key
        config = Path(frozen['input'][model]['config']).name
        records.append(dict(model=key,config=config,**summary))
        stats[key], results[key], losses[key] = summary, data, decomp
    independent = {}
    reference = cache.parent/'reference/verified.json'
    if reference.exists():
        test = read(reference)
        assert test['passed'] and test['binding'] == audit['binding']
        assert digest(Path(__file__).with_name('navsim_epdms_reference.py')) == test['source']
        assert len(test['pairs']) == 4
        assert set(test['reference']) == set(methods)
        loc = {t:i for i,t in enumerate(pred['tokens'])}
        prior = {row['token']:row['previous_token'] for row in rows}
        for key, group in test['reference'].items():
            errors = [group['max_raw_error'], group['max_state_error']]
            for log_name, (prev, now) in test['pairs'].items():
                assert pred['logs'][loc[now]] == log_name == pred['logs'][loc[prev]]
                assert prior[now] == prev
                target = np.array([group['second_frames'][now][k] for k in NAMES])
                errors.append(float(np.abs(results[key][loc[now]] - target).max()))
            assert np.isfinite(errors).all() and max(errors) < 1e-12
            independent[key] = max(errors)
    logs, inv = np.unique(pred['logs'],return_inverse=True)
    inv = inv.ravel()
    samples = np.random.default_rng(0).integers(len(logs),size=(5000,len(logs)))
    denom = np.bincount(inv)[samples].sum(1)
    comparisons = {}
    for j, method in enumerate(methods):
        for ref in methods[:j]:
            delta = results[method][:,-1] - results[ref][:,-1]
            ec_delta = results[method][:,-2] - results[ref][:,-2]
            boot = np.bincount(inv,weights=delta)[samples].sum(1) / denom
            comparisons[method+'-'+ref] = dict(delta=float(delta.mean()),
                ci95=np.quantile(boot,[.025,.975]).tolist(), wins=int((delta>1e-9).sum()),
                losses=int((delta< -1e-9).sum()),ties=int((np.abs(delta)<=1e-9).sum()),
                ec_gained=int((ec_delta==1).sum()), ec_lost=int((ec_delta==-1).sum()))
    with (out/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    evidence = [out/'verified.json',cache/'completed.json',out/'summary.csv']
    if independent:
        evidence.append(reference)
    hashes = {str(f):digest(f) for f in evidence}
    hashes['env/e2e/summarize_navsim_epdms.py'] = digest(__file__)
    atomic_json(out/'summary.json',dict(split='navtest',frames=len(times),logs=len(logs),methods=stats,
        loss_breakdown=losses,paired_log_bootstrap=comparisons,seed=0,resamples=5000,
        agent_path_max_errors=independent,
        hashes=hashes))
    for r in records:
        print(r['model'],*(f'{r[k]:.6f}' for k in ('EPDMS',*NAMES[:-1])),r['zero_count'],r['ec_pairs'])


def plot(out, path):
    """Show paired uncertainty and account for the entire distance from a perfect score."""
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    x = read(out/'summary.json')
    spec = read(out/'inputs.json')
    colors = ('#344F70', '#26A39B', '#ED9A43', '#9769B3', '#DC6862', '#64A5DC')
    ink, muted, grid = '#132E43', '#4D6279', '#DDE6EF'
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(n for n in ('Droid Sans Fallback','Noto Sans CJK SC','Noto Sans CJK JP','SimHei') if n in fonts)
    mpl.rcParams.update({'font.family':['DejaVu Sans',cjk],
                         'font.size':11,'text.color':ink,'ytick.color':ink,'xtick.color':muted,
                         'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
                         'axes.edgecolor':grid,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
    rows = list(x['methods'])
    fig = plt.figure(figsize=(14,5.5))
    fig.text(.02,.927,'NAVSIM  /  navtest    单阶段 EPDMS 与分项失分',fontsize=19,weight='bold')
    fig.text(.02,.856,'12,146 帧   ·   136 个日志   ·   同帧配对   ·   置信区间按日志重采样 5,000 次',color=muted)
    labels, diff, gap = [fig.add_axes([left,.216,width,.515]) for left,width in
                         [(.02,.335),(.387,.235),(.674,.3)]]
    for ax in (labels,diff,gap):
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_yticks([])
        ax.grid(axis='x',color=grid,linewidth=.7)
        ax.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
        ax.tick_params(pad=8,labelsize=10)
        ax.axhline(4.5,color=grid,lw=1)
    labels.axis('off')
    labels.text(0,1.065,'模型与选轨',transform=labels.transAxes,weight='bold')
    labels.text(.98,1.065,'EPDMS / 100',ha='right',transform=labels.transAxes,weight='bold')
    diff.text(.5,1.065,'相对 navsim_base.json 的分差和 95% 区间',ha='center',
              transform=diff.transAxes,fontsize=10.5)
    gap.text(.5,1.065,'相对满分的失分构成',ha='center',transform=gap.transAxes,weight='bold')
    diff.axvline(0,color=muted,lw=1.2,zorder=1)
    for i,k in enumerate(rows):
        label = Path(spec['v3' if k=='v3_adapted' else k]['config']).name
        label += {'v3':'   默认','v3_adapted':'   调权','v2a':'   历史对照'}.get(k,'')
        labels.text(0,i,label,va='center',fontsize=10.7)
        labels.text(.98,i,f"{100*x['methods'][k]['EPDMS']:.2f}",ha='right',va='center',weight='bold',fontsize=13)
        if i:
            comparison = x['paired_log_bootstrap'][k+'-base']
            low, high = 100*np.array(comparison['ci95'])
            value = 100*comparison['delta']
            color = '#117B75' if value >= 0 else '#B45426'
            diff.plot([low,high],[i,i],lw=2.7,color=color,solid_capstyle='round')
            diff.plot(value,i,marker='o',ms=9,markeredgecolor='white',color=color)
        else:
            diff.plot(0,i,marker='D',ms=6,color=muted)
        left = 0
        for color,loss in zip(colors,x['loss_breakdown'][k].values(),strict=True):
            gap.barh(i,100*loss,left=left,height=.55,color=color)
            left += 100*loss
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,
                ['乘法项合计','进度 EP','碰撞时间 TTC','车道保持 LK','历史舒适 HC','跨帧舒适 EC'])],
               loc='lower center',bbox_to_anchor=(.5,.02),ncol=6,frameon=False,fontsize=10.5)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out','cache','devkit'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--figure',type=Path)
    a = parser.parse_args()
    summarize(a.out,a.cache,a.devkit)
    if a.figure:
        plot(a.out,a.figure)
