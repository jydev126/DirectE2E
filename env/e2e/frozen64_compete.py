"""E2 fusion audit and compact plotting data for E3."""
import pandas as pd
from env.e2e.frozen64_common import gated, OUT, I, eq, save, atomic_json, np, bootstrap


def choice(s,sel):
    return np.where(s[I,sel]==s.max(1),sel,s.argmax(1))


if __name__=='__main__':
    ds,b=gated()
    boot=bootstrap(b['logs'])
    summary={}
    for j,d in enumerate(ds):
        sel=d['sel']
        name=d['name']
        r=d['R']
        s=d['score'].astype(float)
        m=d['metrics']
        good=d['good']
        safe=(m[...,[0,1,3]]==1).all(2)
        bad=~good[I,sel]
        # Subtract the raw logit, since the log-normalizer is constant per frame.
        alt=choice(s-.1*d['im'].astype(float),sel)
        ref=np.where(good,s,-np.inf).argmax(1)
        higher=good&(r>r[I,sel,None])
        gap=d['terms'][I,sel]-d['terms'][I,ref]
        np.testing.assert_allclose(gap.sum(1),s[I,sel]-s[I,ref],atol=1e-12,rtol=0)
        lead=np.array(['R','C','H','I','residual'])[gap.argmax(1)]
        frame=pd.DataFrame(dict(token=b['tokens'],log_name=b['logs'],time_us=b['time_us'],
            run_id=name,protocol='v1.1',split='navtest',method='without_I',
            baseline_selected=sel,ref_idx=np.where(good.any(1),ref,-1),R=r[I,sel],DAC=good[I,sel],
            new_selected=alt,compliant=good.any(1),higher=higher.any(1),safe=safe.any(1),
            higher_safe=(higher&safe).any(1),noI_DAC=good[I,alt],noI_PDMS=m[I,alt,6],
            noI_safe=safe[I,alt],lead=np.where(good.any(1),lead,'none')))
        for k,key in enumerate(['R','C','H','I','residual']):
            frame['delta_'+key]=np.where(good.any(1),gap[:,k],np.nan)
        frame.to_csv(OUT/name/'without_I.csv',index=False)
        result={}
        for key,mask in dict(all=bad,low=bad&(r[I,sel]<.9),high=bad&(r[I,sel]>=.9),high97=bad&(r[I,sel]>=.97)).items():
            fr=frame[mask]
            result[key]=dict(n=len(fr),**{k:int(fr[k].sum()) for k in
                                  ['compliant','higher','safe','higher_safe','noI_DAC','noI_safe']},
                positive=boot(mask&(m[I,alt,6]>0),mask),lead=fr.lead.value_counts().to_dict(),
                higher_lead=fr[fr.higher].lead.value_counts().to_dict(),tokens=fr.token.tolist())
        result['full_noI']=dict(PDMS=float(m[I,alt,6].mean(dtype=float)),zeros=int((m[I,alt,6]==0).sum()),
                           added_DAC=int((~bad&~good[I,alt]).sum()),changed=int((alt!=sel).sum()))
        summary[name]=result
        print(name,result['low']['n'],result['low']['positive'],result['low']['lead'])
        eq(result['low']['n'],[11,67][j])
        with np.load(OUT/name/'candidate_metrics.npz') as z:
            p=m[...,6]
            arrays={}
            for method in ['I','S']:
                order=z[method+'_rank'].argsort(1)
                arrays[method]=np.maximum.accumulate(p[I[:,None],order],axis=1)
            save(OUT/name/'plot.npz',p=p,selected=p[I,sel],**arrays)
    atomic_json(OUT/'competition.json',summary)
