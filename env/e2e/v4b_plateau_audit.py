"""Paired, log-level V4-B diagnostics using frozen selections and official CPU scores."""
import argparse
import numpy as np
import pandas as pd

from env.e2e.listwise_cache import METRICS, atomic_json, digest, read
from env.e2e.v4b_compare import H, V, NAMES, compare, close
from env.e2e.v4b_plateau import (CFG, EQ, LOCK, METHODS, OUT, ROOT, TEST, checked_cal, get_lock, guard,
                                 nonroad, road, select, shards)
from env.e2e.v4b_stage2 import audited_v2, metrics_summary

HARD = OUT/'navhard'
CAL = 'calibrated'
REFERENCES = ('v4', CAL)


def distribution(steps, keep):
    x = steps[keep].astype(float)
    if not len(x):
        return dict(n=0)
    m = x.min(-1)
    second = np.partition(x, 1, axis=-1)[:, 1]
    return dict(n=len(x), q05_25_50_75_95=np.quantile(m,[.05,.25,.5,.75,.95]).tolist(),
                negative=int((m < 0).sum()), one_negative=int(((x < 0).sum(1) == 1).sum()),
                any_step_negative_rate=float((x < 0).mean()), lt_15cm=int((m < .15).sum()),
                lt_25cm=int((m < .25).sum()), mean_min=float(m.mean()),
                mean_min_minus_second=float((m - second).mean()))


def test(table, lock):
    with np.load(OUT/'val.npz') as data:
        for m in METHODS:
            j = next(r['col'] for r in lock['rows'] if r['method'] == m and r['params'] == lock[m])
            compare(table, 'val', data['logs'], METRICS, data['calibrated'], data['metrics'][:,j], CAL, m)
    v1, v2, sel = {}, {}, {}
    path = V/'epoch_8/pdms.npz'
    assert digest(path) == read(path.with_suffix('.json'))['sha256']
    with np.load(path) as data:
        tokens, logs, v1['v4'] = data['tokens'], data['logs'], data['metrics']
    out = OUT/'navtest'
    assert read(out/'frozen.json')['lock'] == digest(LOCK)
    for root in (V/'epdms_epoch_8', TEST, out):
        for key in ('cache','source'):
            assert read(root/'protocol.json')[key] == read(out/'protocol.json')[key]
        assert digest(root/'predictions.npz') == read(root/'frozen.json')['predictions_sha256']
        with np.load(root/'predictions.npz') as data:
            pred = dict(data)
        EQ(tokens, pred['tokens'])
        EQ(logs, pred['logs'])
        for j, name in enumerate(pred['methods']):
            key = 'v4' if root == V/'epdms_epoch_8' else str(name)
            v2[key] = audited_v2(root, pred, name, j)
            sel[key] = pred['selected'][:,j]
            if key != 'v4':
                EQ(pred['names'], METRICS)
                v1[key] = pred['metrics'][:,j]
                metrics_summary(v1[key])
            close(v1[key][:,-1], pred['pdms'][:,j])
    for method in METHODS:
        same = sel[method] == sel[CAL]
        close(v1[method][same], v1[CAL][same])
        close(v2[method][same,:8], v2[CAL][same,:8])
        for ref in REFERENCES:
            for scope, data, labels in [('pdms', v1, METRICS), ('epdms', v2, NAMES)]:
                compare(table, scope, logs, labels, data[ref], data[method], ref, method)
    return {m: int((sel[m] != sel[CAL]).sum()) for m in METHODS}


def records(root):
    proof = read(root/'passed.json')
    assert proof['passed'] and proof['valid'] == 5912 and proof['pairs'] == 225
    for k, sha in proof['hashes'].items():
        assert digest(root/k) == sha
    def load(name):
        return pd.read_csv(root/(name+'.csv'), dtype={'token':str,'parent':str}, float_precision='round_trip')
    frames, chains = load('tokens').set_index('token'), load('chains').set_index('parent')
    assert frames.index.is_unique and chains.index.is_unique and len(chains) == 450
    data = {s:chains[[s+'_'+n for n in NAMES]].to_numpy() for s in ('stage1','stage2','combined')}
    for s,x in data.items():
        close(x.mean(0), [proof['scores'][s][k] for k in NAMES])
    close(data['stage1']*data['stage2'], data['combined'])
    close(data['stage1'], frames.loc[chains.index, list(NAMES)])
    close(data['stage2'], pool(frames, chains.index))
    return frames, chains, data


def pool(df, parents, weight=None):
    second = df[df.stage == 2]
    weights = second.weight if weight is None else weight.loc[second.index]
    close(weights.groupby(second.parent).sum().loc[parents], 1.)
    return second[list(NAMES)].mul(weights,axis=0).groupby(second.parent).sum().loc[parents].to_numpy()


def collisions(c, scores, lock, choices):
    binding = read(HARD/'binding.json')
    meta = read(HARD/'audit.json')
    assert digest(HARD/'audit.npz') == meta['sha256'] and binding['lock'] == digest(LOCK)
    with np.load(HARD/'audit.npz') as data:
        tokens, results = data['tokens'], data['metrics']
        EQ(tokens, binding['added'])
        EQ(data['names'], NAMES[:8])
        idx = pd.Index(c['tokens']).get_indexer(tokens)
        assert (idx >= 0).all()
        chosen = {m:sel[idx] for m,sel in choices.items()}
        for name,k in chosen.items():
            EQ(k, data[name])
            close(results[np.arange(len(k)),k], scores[name].loc[tokens,list(NAMES[:8])])
    a = {k:v[idx] for k,v in c.items()}
    margin = a['road_M_hat'].astype(float)
    zcol = a['z_safe'][...,1].astype(float)
    base = nonroad(a)
    params = checked_cal()['calibrated']
    r = road(margin, **params)
    final = base + r
    s = chosen[CAL]
    ii = np.arange(len(s))
    EQ(s, final.argmax(1))
    nc, dac, ttc = results[...,0], results[...,1], results[...,5]
    EQ(nc[ii,s], 0.)
    col = -CFG['energy']['alpha_col']*np.logaddexp(0., -zcol)
    hw = -CFG['energy']['alpha_hw']*np.logaddexp(0., -a['z_safe'][...,2].astype(float))
    im = CFG['energy']['w_im']*a['z_im'].astype(float)
    jerk = -CFG['energy']['w_jerk']*a['jerk_norm'].astype(float)
    def gap(v):
        return v-v[ii,s,None]
    close(gap(base), gap(col)+gap(hw)+gap(im)+gap(jerk))
    better = nc > 0
    pos = margin > 0
    strict = (nc == 1) & pos & (dac == 1)
    reversed_by_road = (gap(base) > 0) & (gap(r) < 0) & (gap(final) < 0)
    candidates = dict(higher_NC=better, NC1=nc == 1, NC1_DAC1=(nc == 1)&(dac == 1),
                      higher_NC_positive=better&pos, higher_NC_positive_DAC1=better&pos&(dac == 1),
                      strict=strict, strict_TTC1=strict&(ttc == 1), higher_predicted_col_positive=(gap(zcol)>0)&pos)
    report = {}
    detail = pd.DataFrame(index=pd.Index(tokens, name='token'))
    detail['log'] = scores[CAL].loc[tokens,'log_name']
    detail['offset_m'] = scores[CAL].loc[tokens,'lateral_m']
    detail['v4_NC'] = scores['v4'].loc[tokens,'NC']
    detail['v4_DAC'] = scores['v4'].loc[tokens,'DAC']
    for name, valid in candidates.items():
        detail[name] = valid.sum(1)
        report[name] = {}
        for label,mask in dict(exists=valid, lower_M=valid&(gap(margin)<0),
                               higher_col=valid&(gap(zcol)>0), road_reversal=valid&reversed_by_road,
                               road_reversal_higher_col=valid&reversed_by_road&(gap(zcol)>0)).items():
            count = mask.any(1)
            report[name][label] = int(count.sum())
            if label == 'road_reversal':
                detail[name+'_reversal'] = count
    chosen['no_road'] = base.argmax(1)
    # These single-term removals are descriptive checks on the 39 failed pools only.
    chosen['no_im'] = (final - im).argmax(1)
    # A higher non-road score with at least as much margin rules out a win under
    # every nondecreasing road function. Absence of dominance is only necessary.
    dominated = ((margin[:,:,None] >= margin[:,None,:]) &
                 (base[:,:,None] > base[:,None,:] + 1e-12)).any(1)
    detail['strict_undominated'] = (strict & ~dominated).sum(1)
    report['strict_all_dominated'] = int((strict.any(1) & ~(strict & ~dominated).any(1)).sum())
    # For a strict alternative take the best road-free score. No missing fallback is counted.
    chosen['best_strict'] = np.where(strict,base,-np.inf).argmax(1)
    for name,k in chosen.items():
        valid = strict.any(1) if name == 'best_strict' else np.ones(len(k),bool)
        for key, val in dict(index=k, NC=nc[ii,k], DAC=dac[ii,k], TTC=ttc[ii,k],
                             M=margin[ii,k], p_col=np.exp(col[ii,k]/CFG['energy']['alpha_col'])).items():
            detail[name+'_'+key] = np.where(valid,val,np.nan)
        if name == 'best_strict':
            for key,v in dict(col=col,hw=hw,im=im,jerk=jerk,nonroad=base,road=r,score=final).items():
                detail['alternative_minus_cal_'+key] = np.where(valid,gap(v)[ii,k],np.nan)
        report['pick_'+name] = dict(n=int(valid.sum()), changed=int(((k!=s)&valid).sum()),
            NC_gt0=int((better[ii,k]&valid).sum()), NC1=int(((nc[ii,k]==1)&valid).sum()),
            NC1_DAC1=int(((nc[ii,k]==1)&(dac[ii,k]==1)&valid).sum()),
            NC1_DAC1_TTC1=int(((nc[ii,k]==1)&(dac[ii,k]==1)&(ttc[ii,k]==1)&valid).sum()),
            strict=int((strict[ii,k]&valid).sum()), DAC0=int(((dac[ii,k]==0)&valid).sum()))
    cols = ['alternative_minus_cal_'+k for k in ('col','hw','im','jerk')]
    mask = (detail.strict > 0) & ~detail.strict_reversal
    detail.loc[mask, 'largest_nonroad_penalty'] = detail.loc[mask, cols].idxmin(axis=1).str.split('_').str[-1]
    report['largest_nonroad_penalty'] = detail.largest_nonroad_penalty.value_counts().to_dict()
    report['logs'] = int(detail.log.nunique())
    report['v4_NC1'] = int((detail.v4_NC == 1).sum())
    report['M_audit_DAC1'] = distribution(a['road_m_hat'], dac == 1)
    report['M_audit_NC1_DAC1'] = distribution(a['road_m_hat'], (nc == 1)&(dac == 1))
    detail.to_csv(OUT/'added_nc.csv')
    frame = pd.DataFrame(dict(token=np.repeat(tokens,64), candidate=np.tile(np.arange(64),len(idx))))
    for j, name in enumerate(NAMES[:8]):
        frame[name] = results[..., j].ravel()
    for key,v in dict(M=margin,p_col=np.exp(col/CFG['energy']['alpha_col']),d_col=gap(col),d_hw=gap(hw),
                      d_im=gap(im),d_jerk=gap(jerk),d_base=gap(base),d_road=gap(r),d_total=gap(final),
                      strict=strict,reversal=reversed_by_road,dominated=dominated).items():
        frame[key] = v.ravel()
    frame.to_csv(OUT/'audit_candidates.csv',index=False)
    return report


def hard(table, lock):
    paths = dict(v4=H, **{m:ROOT/'navhard/full'/m for m in ('default',CAL)},
                 **{m:HARD/'full'/m for m in METHODS})
    frames, agg, sel = {}, {}, {}
    for m, path in paths.items():
        frames[m], chains, agg[m] = records(path)
        if m == 'v4':
            parents, logs = chains.index, chains.log.to_numpy()
            EQ(logs[::2], logs[1::2])
            EQ(chains.group, np.repeat(np.arange(225),2))
            continue
        EQ(parents, chains.index)
        EQ(logs, chains.log)
        EQ(frames[m].index, frames['v4'].index)
        EQ(frames[m][['lateral_m','stage','parent']], frames['v4'][['lateral_m','stage','parent']])
        with np.load(path/'predictions.npz') as data:
            if m == 'default':
                tokens = data['tokens']
            EQ(tokens, data['tokens'])
            sel[m] = data['selected']
    c = shards(ROOT/'navhard/full', tokens, read(HARD/'binding.json')['plan'])
    EQ(select(c, [lock[m] for m in METHODS]), np.column_stack([sel[m] for m in METHODS]))
    desc = {}
    ref_rows = frames[CAL].loc[tokens]
    second = ref_rows.stage.to_numpy() == 2
    offset = second & (abs(ref_rows.lateral_m.to_numpy()) >= .5)
    dac = ref_rows.DAC.to_numpy()
    steps = c['road_m_hat'][np.arange(len(tokens)), sel[CAL]]
    for label, mask in [('stage2', second), ('offset',offset), ('offset_DAC0',offset & (dac==0))]:
        desc[label] = distribution(steps,mask if label.endswith('0') else mask & (dac == 1))
    for method in METHODS:
        desc[method] = dict(changed_vs_cal=int((sel[method] != sel[CAL]).sum()),
                            changed_stage2=int(((sel[method] != sel[CAL])&second).sum()))
        for ref in REFERENCES:
            a,b = agg[ref],agg[method]
            for tag in ('stage1','stage2','combined'):
                compare(table, tag, logs, NAMES, a[tag], b[tag], ref, method)
            compare(table,'scene',logs[::2],['EPDMS'],*[x['combined'][:,-1].reshape(225,2).mean(1,keepdims=True)
                    for x in (a,b)],ref,method)
            for tag,mask in [('equal',second),('offset',offset)]:
                compare(table,tag,ref_rows.log_name.to_numpy()[mask],NAMES,
                        *[frames[m].loc[tokens[mask],list(NAMES)].to_numpy() for m in (ref,method)],ref,method)
            w = (frames[ref].weight+frames[method].weight)/2.
            within = pool(frames[method],parents,w)-pool(frames[ref],parents,w)
            for tag, change in [('within',within),('weight',b['stage2']-a['stage2']-within)]:
                compare(table,tag,logs,NAMES,np.zeros_like(change),change,ref,method,True)
    desc['added_nc'] = collisions(c, frames, lock, sel)
    return desc


if __name__ == '__main__':
    guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--navtest-only', action='store_true')
    args = parser.parse_args()
    lock = get_lock()
    table = []
    summary = dict(lock=digest(LOCK), source=digest(__file__), navtest_changed=test(table, lock))
    stem = 'test' if args.navtest_only else 'paired'
    if not args.navtest_only:
        summary['navhard'] = hard(table, lock)
    df = pd.DataFrame(table)
    df.to_csv(OUT/(stem+'.csv'),index=False)
    atomic_json(OUT/(stem+'.json'),summary)
    print(df[(df.ref=='v4')&df.scope.isin(['pdms','epdms','scene','stage2','offset'])&
             df.metric.isin(['PDMS','EPDMS','NC','TTC','EP','LK','EC','DAC'])].to_string(index=False))
    print(summary)
