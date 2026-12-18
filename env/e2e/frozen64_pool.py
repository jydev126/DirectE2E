"""E3. Frame-clustered, paired candidate diagnostics."""
import pandas as pd
from scipy.stats import rankdata
from env.e2e.frozen64_common import OUT, META, N, I, METRICS, gated, bootstrap, atomic_json, save, np, eq


def dist(x):
    return dict(n=x.size,mean=float(x.mean()),std=float(x.std()),
                q=np.percentile(x,[5,10,25,50,75,90,95]).tolist())


def analyze(d, j):
    name, sel, m, r = d['name'],d['sel'],d['metrics'],d['R']
    p = m[...,6].astype(float)
    good = d['good']
    safe = (m[...,[0,1,3,5]]==1).all(2)
    ade = np.linalg.norm(d['poses'][...,:2]-target[:,None,:,:2],axis=-1).mean(2)
    with np.load(d['root']/'predictions.npz') as z:
        np.testing.assert_allclose(ade[I,sel],z['ade'][:,0],atol=1e-6)
    print(name,dist(p),p.max(1).mean(),safe.mean(),(p>=.9).sum(1).mean())
    rank = rankdata(-p,axis=1)
    y = good.sum(1)
    u = (rankdata(r,axis=1)*good).sum(1)-y*(y+1)/2
    auc = np.divide(u,y*(64-y),out=np.full(N,np.nan),where=(y>0)&(y<64))
    high = r>=.9
    bad_high = (high&~good).sum(1)
    res = dict(pdms=dist(p),ade=dist(ade),auc=boot(auc),brier=boot(((r-good)**2).mean(1)),
               high_if_bad=boot(bad_high,64-y),bad_if_high=boot(bad_high,high.sum(1)),subsets={})
    f = dict(selected=d['ref'],mean=p.mean(1),oracle=p.max(1),gap=p.max(1)-p[I,sel],
             n95=(p>=.95).sum(1),n90=(p>=.90).sum(1),low=(p<.5).sum(1),zero=(p==0).sum(1),
             safe=safe.sum(1),rank=rank[I,sel],percentile=(64-rank[I,sel])/63,ade=ade.mean(1),
             min_ade=ade.min(1),median_ade=np.median(ade,1),safe_any=safe.any(1))
    for k in [0,1,3,5]:
        f[METRICS[k]]=(m[...,k]==1).sum(1)
    res['safe_bins']=np.histogram(f['safe'],[0,1,2,6,11,65])[0].tolist()
    res['counts']={k:dist(v.astype(float)) for k,v in f.items()}
    c = dict(metrics=m,R=r,score=d['score'],imitation=d['im'],true_rank=rank,safe=safe,ade=ade)
    for method,x,ks in [('I',d['im'],[1,3,5,10]),('S',d['score'],[1,3,5,10,64]),
                        ('noR',d['score']-d['terms'][...,0],[5])]:
        order = np.lexsort((np.arange(64)[None,:]!=sel[:,None],-x),axis=1)
        if method=='S':
            eq(order[:,0],sel)
        c[method+'_rank']=(order.argsort(1)+1).astype('u1')
        for k in ks:
            key=method+str(k)
            ix=(I[:,None],order[:,:k])
            px=p[ix]
            best=px.max(1)
            sub=dict(mean=px.mean(1),dac_bad=(~good[ix]).mean(1),nc_bad=(m[...,0][ix]<1).mean(1),
                     safe=safe[ix].mean(1),cover=best>=.9,oracle=best,gap=best-p[I,sel])
            res['subsets'][key]={s:float(v.mean()) for s,v in sub.items()}
            f.update({key+'_'+s:v for s,v in sub.items()})
    for method in ['I','S']:
        inside=f[method+'5_cover']
        res[method+'_funnel']=dict(pool=int((f['n90']>0).sum()),miss=int(((f['n90']>0)&~inside).sum()),
            in5=int(inside.sum()),in5_lost=int((inside&(p[I,sel]<.9)).sum()))
    ids=dict(token=d['tokens'],log_name=d['logs'],time_us=b['time_us'],baseline_selected=sel)
    save(OUT/name/'candidate_metrics.npz',**ids,**c,candidate_idx=np.arange(64),metric_names=METRICS)
    pd.DataFrame(dict(run_id=name,protocol='v1.1',split='navtest',method='baseline',**ids,**f)).to_csv(
        OUT/name/'frame_metrics.csv',index=False)
    res['oracle_zero_tokens']=d['tokens'][(p.max(1)>=.99)&(b['v2'][j,:,-1]==0)].tolist()
    result[name]=res
    return f


if __name__=='__main__':
    ds,b=gated()
    boot=bootstrap(b['logs'])
    result={}
    target=np.load(META)['target']
    x,y=[analyze(d,j) for j,d in enumerate(ds)]
    v,w=b['v2']
    z,t=v[:,-1]==0,w[:,-1]==0
    result['groups']={}
    for label,mask in dict(all=I>=0,normal=~z&~t,common=z&t,new=~z&t,saved=z&~t,
                           DAC=(v[:,1]==1)&(w[:,1]<1),NC=(v[:,0]==1)&(w[:,0]<1)).items():
        group=result['groups'][label]=dict(n=int(mask.sum()))
        for k in x:
            a,c=x[k].astype(float),y[k].astype(float)
            group[k]=dict(v4=float(a[mask].mean()),v5=float(c[mask].mean()),
                          delta=boot((c-a)*mask,mask))
    diff=y['mean']-x['mean']
    result['extremes']=b['tokens'][np.argsort(-abs(diff))[:100]].tolist()
    atomic_json(OUT/'pool.json',result)
    print('E3 verified',result['groups']['all']['mean'])
