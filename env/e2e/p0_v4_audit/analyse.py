"""CPU scan, with exact frozen winner indices, per-log folds and paired uncertainty."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from time import perf_counter
from pathlib import Path

import numpy as np
import diagnostics
from common import OUT, N, NAMES, csv_out, digest, eq, load_frozen, read, save
from operators import SHARED, WEIGHTS, FLOOR, components, project, progress

ROW = np.arange(N)
ONE = (1.,)*3
NONE = ("native",0.,0.,0)


def scan(v, m, fixed, im_terms, gt, dp, folds):
    # Pilot uses only shared temperatures. For each held-out fold the pilot
    # center is chosen exclusively on the other four folds.
    masks = [ROW>=0]+[folds!=f for f in range(5)]
    shared = [(t,)*3 for t in SHARED]
    pilot = []
    for t in shared:
        sel = (fixed(t)+im_terms[NONE]).argmax(1)
        if t==ONE:
            eq(sel,v["selected"])
        pilot.append(m[ROW,sel,6].astype(float))
    centers = [SHARED[np.argmax(np.mean(np.array(pilot)[:,ix],axis=1))] for ix in masks]
    print("shared baseline, best T on all / training folds",np.mean(pilot,axis=1),centers)
    def grid(t):
        return set(shared) | set(product((t-.5,t,t+.5),repeat=3))
    temps = sorted(set.union(*(grid(t) for t in centers)))
    penalties = {(0.,0.):None}
    for rho in (.9,1.):
        y = progress(gt,dp,rho)
        eq(y[gt<=2],1.)
        for w in WEIGHTS:
            penalties[rho,w] = -w*(1-y)
    params = [(temp,spec,r,w) for temp in temps for spec in im_terms for r,w in penalties]
    choices = np.empty((len(params),N),dtype="u1")
    sums = np.empty((len(params),5))
    stops = gt<=2

    def evaluate(item):
        j,safe = item
        pos = j*len(im_terms)*len(penalties)
        for im in im_terms.values():
            total = safe+im
            plain = total.argmax(1)
            for penalty in penalties.values():
                sel = plain if penalty is None else (total+penalty).argmax(1)
                assert np.array_equal(sel[stops],plain[stops])
                choices[pos] = sel
                sums[pos] = np.bincount(folds,weights=m[ROW,sel,6],minlength=5)
                pos += 1

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(evaluate,enumerate(fixed(t) for t in temps)))
    by_id = {k:i for i,k in enumerate(params)}
    assert len(by_id)==len(params)
    def best(f):
        allowed = grid(centers[f])
        vals = sums.sum(1)
        if f:
            vals -= sums[:,f-1]
        def pick(rule):
            return int(max((i for i,(t,s,r,w) in enumerate(params) if t in allowed and rule(t,s,w)),
                           key=lambda i:vals[i]))
        a1 = pick(lambda t,s,w:s==NONE and not w)
        t1 = params[a1][0]
        b = {"A0":by_id[ONE,NONE,0.,0.],"A1-shared":by_id[(centers[f],)*3,NONE,0.,0.],"A1":a1}
        for prefix,t0 in [("",ONE),("A1+",t1)]:
            for op in ("A2a","A2b","A2c16","A2c64","best"):
                def matches(t,s,w):
                    return t==t0 and not w and s!=NONE and (op=="best" or op==s[0]+(str(s[3]) if s[3] else ""))
                b[prefix+("A2-best" if op=="best" else op)] = pick(matches)
        b["A3"] = pick(lambda t,s,w:t==ONE and s==NONE and w)
        b["A4-deploy"] = pick(lambda t,s,w:s!=NONE and not w)
        deploy = params[b["A4-deploy"]][:2]
        b["A4-fixed+GT"] = pick(lambda t,s,w:(t,s)==deploy and w)
        b["A4-ceiling"] = pick(lambda t,s,w:s!=NONE and w)
        b["A4-ceiling-noGT"] = by_id[(*params[b["A4-ceiling"]][:2],0.,0.)]
        return b
    winners = [best(j) for j in range(6)]
    meta = []
    for i,(temps,spec,rho,wp) in enumerate(params):
        family,b,ti,k = spec
        if wp:
            stage = "A3" if spec==NONE and temps==ONE else "A4-ceiling"
        elif spec==NONE:
            stage = "A0" if temps==ONE else "A1-shared" if temps in shared else "A1-fine"
        else:
            stage = "A2" if temps==ONE else "A1+A2" if temps==params[winners[0]["A1"]][0] else "A4-deploy"
        meta.append(dict(id=i,stage=stage,T_R=temps[0],T_C=temps[1],T_H=temps[2],
                         op=family,B=b,T_I=ti,K=k,std_floor=FLOOR if k else 0.,
                         privileged=int(wp>0),rho=rho,w_P=wp,full_grid=int(temps in grid(centers[0]))))
    return choices,meta,winners,centers


def report(v, m, gt, context, choices, meta, winners, folds):
    sel0 = v["selected"]
    still = gt<=2
    length = np.linalg.norm(np.diff(v["poses"][...,:2].astype(float),axis=2,prepend=0.),axis=3).sum(2)
    base = m[ROW,sel0]
    ref = length[ROW,sel0]
    slices = dict(all=ROW,still=ROW[still],moving=ROW[~still],near_stop=ROW[gt<=.5])

    def aggregate(block):
        # Direct frame sums, never unweighted averages of log/fold means.
        reports = [{} for _ in block]
        for name,idx in slices.items():
            sel = block[:,idx]
            x = m[idx,sel]
            dist = length[idx,sel]
            prev = ref[idx]
            z, old = x[:,:,6]==0, base[idx,6]==0
            means = x.mean(axis=1,dtype=float)
            extra = dict(zero=z, NC0=x[:,:,0]==0,DAC0=x[:,:,1]==0,rescued=old&~z,new_zero=z&~old,
                         changed=sel!=sel0[idx],gt_excess_1m=dist>gt[idx]+1.,
                         move_05m=dist>.5,move_1m=dist>1,move_2m=dist>2,
                         new_move_2m=(dist>2)&(prev<=2),saved_move_2m=(dist<=2)&(prev>2))
            sums = {k:a.sum(1).tolist() for k,a in extra.items()}
            gt_mean = float(gt[idx].mean())
            for j,row in enumerate(means):
                reports[j][name] = dict(n=len(idx),**dict(zip(NAMES,row.tolist())),
                    **{k:a[j] for k,a in sums.items()},travel_m=float(dist[j].mean()),gt_m=gt_mean)
        return reports

    with ThreadPoolExecutor(4) as pool:
        stats = [r for batch in pool.map(aggregate,[choices[j:j+32] for j in range(0,len(choices),32)])
                 for r in batch]
    csv_out("grid.csv",[dict(**meta[j],slice=name,**group[name])
                       for j,group in enumerate(stats) for name in slices])
    data, short, picks = {},[],{}
    for key,i in winners[0].items():
        selection = choices[i]
        picks[key] = selection
        data[key] = dict(params=meta[i],**stats[i])
        for name in slices:
            short.append(dict(method=key,slice=name,**meta[i],**data[key][name]))
    for key in ["A1","A4-deploy","A3","A4-ceiling"]:
        held = np.array([w[key] for w in winners[1:]])
        selection = choices[held[folds],ROW]
        label = key+"-OOF"
        picks[label] = selection
        data[label] = dict(ids=held.tolist(),**aggregate(selection[None])[0])
        for name in slices:
            short.append(dict(method=label,slice=name,**dict.fromkeys(meta[0],""),**data[label][name]))
    csv_out("summary.csv",short)
    cases = []
    for i in slices["still"]:
        row = dict(token=v["tokens"][i],log=context["logs"][i],gt_m=gt[i],vx=v["ego"][i,0])
        for key in ("A0","A4-deploy","A4-ceiling"):
            k = picks[key][i]
            row[key] = k
            row[key+"_travel_m"] = length[i,k]
            row[key+"_NC"],row[key+"_DAC"] = m[i,k,:2]
        cases.append(row)
    csv_out("still.csv",cases)
    np.savez(OUT/"selections.npz",tokens=v["tokens"],fold=folds,choices=choices,**picks)
    _,logs = np.unique(context["logs"],return_inverse=True)
    count = len(np.unique(logs))
    rng = np.random.default_rng(0)
    resamples = rng.multinomial(count,np.ones(count)/count,size=5000).astype(float)
    total = resamples@np.bincount(logs)
    paired = []
    for key in picks:
        refs = ["A0"]
        if key in ("A4-ceiling","A4-fixed+GT"):
            refs.append("A4-deploy")
        if key=="A4-ceiling":
            refs.append("A4-ceiling-noGT")
        if key=="A4-ceiling-OOF":
            refs.append("A4-deploy-OOF")
        for other in refs:
            delta = m[ROW,picks[key]].astype(float)-m[ROW,picks[other]]
            for j,name in enumerate(NAMES):
                bylog = np.bincount(logs,weights=delta[:,j])
                lo,hi = np.quantile(resamples@bylog/total,[.025,.975])
                paired.append(dict(method=key,reference=other,metric=name,mean=delta[:,j].mean(),lo=lo,hi=hi))
    csv_out("paired.csv",paired)
    return data


def main():
    start = perf_counter()
    v,m,geo,official = load_frozen()
    assets = read(OUT/"assets.json")
    assert geo==assets["geometry"] and official==assets["official"]
    for name,suffix in [("context","npz"),("events","csv")]:
        assert digest(OUT/(name+"."+suffix))==assets[name]
    with np.load(OUT/"context.npz") as f:
        context = dict(f)
    eq(context["tokens"],v["tokens"])
    base,fixed,im_terms = components(v)
    eq((fixed(ONE)+im_terms[NONE]).argmax(1),v["selected"])
    diagnostics.run(v,m,base)
    gt,dp,left = project(context["gt_traj"],v["poses"])
    assert np.isfinite(dp).all() and (dp>=0).all() and (dp<=gt[:,None]).all()
    np.savez(OUT/"progress.npz",tokens=v["tokens"],d_gt=gt,d_pred=dp,left=left)
    logs = context["logs"]
    folds = np.full(N,-1)
    for f,group in enumerate(np.array_split(np.random.default_rng(0).permutation(np.unique(logs)),5)):
        folds[np.isin(logs,group)] = f
    assert (folds>=0).all() and len(set(logs))==214
    print("diagnostics + projection",perf_counter()-start)
    choices,meta,winners,centers = scan(v,m,fixed,im_terms,gt,dp,folds)
    print("scanned",len(meta),perf_counter()-start)
    data = report(v,m,gt,context,choices,meta,winners,folds)
    for k,row in data.items():
        print(k,row.get("params",{}).get("id"),row["all"]["PDMS"],row["all"]["zero"])
    save("results.json",dict(summary=data,grid_size=len(meta),shared_centers=centers,winners=winners,
         source={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
         assets=digest(OUT/"assets.json"),targets=digest(OUT/"targets.csv"),
         seconds=perf_counter()-start))
    print("done",perf_counter()-start)


if __name__ == "__main__":
    main()
