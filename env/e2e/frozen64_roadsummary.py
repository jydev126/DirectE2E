"""E2 paired transition tables and case links. CPU-replayed V5-C is explicitly approximate."""
import pandas as pd
from env.e2e.frozen64_common import OUT, np, eq, atomic_json, bootstrap


def adjacent(frame,sequence):
    rows={'n':len(frame)}
    for x,y in zip(sequence,sequence[1:]):
        rows[x+'_'+y]=[int(((frame[x]==u)&(frame[y]==v)).sum()) for u,v in [(1,0),(0,1)]]
    for k in sequence:
        t=k+'_t'
        if t in frame and frame[t].notna().any():
            rows[t]=float(frame[t].median())
    return rows


def report(df):
    winner=df[df.selected]
    bad=winner[~winner.DAC]
    seq=['knot','open','tracked','DAC']
    result={}
    for name,fr in dict(audited=df,selected=winner,bad=bad,high97=bad[bad.R>=.97],
                        low=bad[bad.R<.9]).items():
        result[name]=adjacent(fr,seq)
        result[name]['knot_bad']=int((~fr.knot).sum())
        result[name]['only_tracking']=int((fr.open&~fr.tracked).sum())
        result[name]['interpolation']=int((fr.knot&~fr.open).sum())
    result['cases']=dict(tracking=bad[bad.open].token.tolist(),high97=bad[bad.R>=.97].token.tolist(),
                         rescued=winner[~winner.open&winner.DAC].token.tolist())
    return result


if __name__=='__main__':
    result={}
    val,test=[pd.read_csv(OUT/f'events_{s}.csv',dtype={'token':str},float_precision='round_trip')
              for s in ('val','navtest')]
    for n,g in test.groupby('run_id'):
        assert g.selected.sum()==12146
        result[n]=report(g)
    winners=[test[(test.run_id==n)&test.selected].sort_values('token') for n in ['V4','V5-C']]
    eq(winners[0].token.to_numpy(),winners[1].token.to_numpy())
    eq(winners[0].log_name.to_numpy(),winners[1].log_name.to_numpy())
    paired=bootstrap(winners[0].log_name)
    result['paired']={}
    for label,fn in [('raw',lambda x:~x.knot&~x.DAC),('interpolation',lambda x:x.knot&~x.open&~x.DAC),
                     ('tracking',lambda x:x.open&~x.DAC),('bad',lambda x:~x.DAC)]:
        lhs,rhs=[fn(f).to_numpy(dtype=float) for f in winners]
        result['paired'][label]=paired(rhs-lhs)
    assert val.selected.sum()==18179
    result['val']=report(val)
    shape=pd.read_csv(OUT/'val_shape.csv')
    f=val.merge(shape,on=['frame','candidate_idx'],validate='1:1')
    assert len(f)==len(shape)
    f['mismatch']=np.select([f.y&~f.DAC,~f.y&f.DAC],['missed','overflagged'],'both_bad')
    f['first_change']=np.select([f.y!=f.y_replay,f.y_replay!=f.circle20,f.circle20!=f.corner20,
                                f.corner20!=f.knot,f.knot!=f.open,f.open!=f.tracked,f.tracked!=f.DAC],
                              ['numeric','map_or_grid','body','20_to_8','interpolation','tracking','rule'],'none')
    f.to_csv(OUT/'val_differences.csv',index=False)
    missed=f.y&~f.DAC
    for name,mask in dict(missed=missed,reverse=~f.y&f.DAC,winner=missed&f.selected,
                           flagged=~f.y&~f.DAC&f.selected,missed97=missed&(f.R>=.97)).items():
        group=f[mask]
        x=group[group.matched&(group.uncovered==0)&(group.y==group.y_replay)]
        result[name]=dict(total=len(group),uncovered=int((group.uncovered>0).sum()),
            unmatched=int((~group.matched).sum()),flips=int((group.y!=group.y_replay).sum()),
            median_margin=float(group.margin_sdf.median()),first=x.first_change.value_counts().to_dict(),
            knot_bad=int((~group.knot).sum()),interpolation=int((group.knot&~group.open).sum()),
            only_tracking=int((group.open&~group.tracked).sum()),reverse_open=int((~group.open&group.tracked).sum()),
            transitions=adjacent(x,['y','circle20','corner20','knot','open','tracked','DAC']))
        print(name,result[name])
    result['val']['cases']['label_miss']=f.loc[missed&f.selected,'token'].tolist()
    result['val']['cases']['all_label_miss']=f.loc[missed,'token'].unique().tolist()
    selected=val[val.selected].sort_values('frame')
    eq(selected.frame,np.arange(18179))
    boot=bootstrap(selected.log_name)
    result['val']['tracking_given_miss']=boot((selected.y&~selected.DAC&selected.open).to_numpy(),
                                              (selected.y&~selected.DAC).to_numpy())
    import time
    for _ in range(120):
        if (OUT/'v5_val_replay.npz').exists():
            break
        time.sleep(5)
    with np.load(OUT/'v5_val_replay.npz') as d:
        idx=d['idx']
        eq(selected.token.to_numpy()[idx],d['token'])
        eq(d['DAC'][np.arange(len(idx)),d['baseline_selected']],False)
        steps=d['steps'][np.arange(len(idx)),d['baseline_selected']]
        x=pd.DataFrame(dict(token=d['token'],log_name=selected.log_name.to_numpy()[idx],
            time_us=selected.time_us.to_numpy()[idx],baseline_selected=d['baseline_selected'],
            cpu_selected=d['cpu_selected'],margin=steps.min(1),error_m=d['error'],
            R=d['R'][np.arange(len(idx)),d['baseline_selected']],valid=d['invalid'][np.arange(len(idx)),d['baseline_selected']]==0))
        x['approx_y']=x.margin>=0
        x.to_csv(OUT/'val_approx_v5.csv',index=False)
        result['approx_v5']=dict(n=len(x),same=int((x.baseline_selected==x.cpu_selected).sum()),
            valid=int(x.valid.sum()),error_quantiles=np.quantile(x.error_m,[.5,.9,.95,1]).tolist())
        for name,mask in dict(all=x.valid,cm=x.valid&(x.error_m<.01),mm=x.valid&(x.error_m<.001),
                              clear=x.valid&(x.error_m<.01)&(abs(x.margin)>.02)).items():
            result['approx_v5'][name]=dict(n=int(mask.sum()),positive=int((mask&x.approx_y).sum()),
                high=int((mask&(x.R>=.97)).sum()),high_positive=int((mask&x.approx_y&(x.R>=.97)).sum()))
    atomic_json(OUT/'geometry.json',result)
