"""A0 only. The oracle index is confined to the descriptive paired table."""
import csv
from collections import Counter

import numpy as np
from common import OUT, N, csv_out, eq, save

ROW = np.arange(N)
BINS = [.5,.8,.9,.95,.99,.995,.999]
LABELS = ["<0.5"]+[f"[{a},{b})" for a,b in zip(BINS,BINS[1:])]+[">=0.999"]


def calibration(v, m):
    records = []
    for j, head, metric, k in [(0,"R","DAC",1),(1,"C","NC",0),(2,"H","TTC",3)]:
        p = 1/(1+np.exp(-v["z_safe"][...,j].astype(float)))
        for scope in ("pool","winner"):
            prob, out = p, m[...,k]
            if scope == "winner":
                prob, out = prob[ROW,v["selected"]], out[ROW,v["selected"]]
            idx = np.searchsorted(BINS, prob, side="right")
            for i,label in enumerate(LABELS):
                sel = idx==i
                x = out[sel]
                n = len(x)
                passed = int((x==1).sum())
                records.append(dict(scope=scope, head=head, outcome=metric, bin=label, n=n,
                                    mean_p=float(prob[sel].mean()) if n else None, passed=passed,
                                    failed=n-passed, zero=int((x==0).sum()), partial=int((x==.5).sum()),
                                    pass_rate=passed/n if n else None, fail_rate=(n-passed)/n if n else None))
    csv_out("calibration.csv",records)


def pairs(v, m, terms):
    chosen = v["selected"]
    zero = m[ROW,chosen,6]==0
    safe = (m[...,:2]==1).all(2)
    oracle = np.where(safe,m[...,6],-1).argmax(1)
    idx = np.flatnonzero(zero & safe.any(1))
    a,b = chosen[idx],oracle[idx]
    d = np.stack([x[idx,a]-x[idx,b] for x in terms],axis=1)
    safety = d[:,:3].sum(1)
    total = d.sum(1)
    assert (total>=-1e-5).all()
    # Check the jerk-only reversal explicitly instead of assuming every reversal is imitation.
    kind = np.where(safety>0,"safety",np.where(safety==0,"tie",
                    np.where(safety+d[:,4]<0,"imitation","jerk_sufficient")))
    names = ["R","C","H","I","J","safety","total"]
    matrix = np.column_stack([d,safety,total])
    records = []
    for j,i in enumerate(idx):
        rec = dict(index=i,token=v["tokens"][i],winner=a[j],safe=b[j],NC=m[i,a[j],0],
                   DAC=m[i,a[j],1],safe_PDMS=m[i,b[j],6],n_safe=safe[i].sum(),kind=kind[j],
                   imitation_alone=int(safety[j]+d[j,3]>0))
        for name,col in zip(names,matrix[j]):
            rec["delta_"+name] = col
        for name,x in zip(names,terms):
            rec["winner_"+name],rec["safe_"+name] = x[i,a[j]],x[i,b[j]]
        records.append(rec)
    csv_out("pairs.csv",records)
    groups = []
    for scope, subset in [("all",idx>=0),("NC",m[idx,a,0]==0),("DAC",m[idx,a,1]==0)]:
        for label in ["all","safety","imitation","jerk_sufficient","tie","safety_behind"]:
            mask = subset & ((safety<0) if label=="safety_behind" else (kind==label)|(label=="all"))
            n = int(mask.sum())
            rec = dict(scope=scope,kind=label,n=n,share=float(n/subset.sum()),
                       mean_safe_PDMS=float(m[idx[mask],b[mask],6].mean(dtype=float)) if n else None,
                       imitation_alone=int((mask & (safety+d[:,3]>0)).sum()))
            for fn in (np.mean,np.median):
                for name,col in zip(names,matrix.T):
                    rec[fn.__name__+"_"+name] = float(fn(col[mask])) if n else None
            groups.append(rec)
    csv_out("contributions.csv",groups)
    return dict(zero=int(zero.sum()), paired=len(idx), no_safe=int((zero & ~safe.any(1)).sum()),
                unpaired=v["tokens"][zero & ~safe.any(1)].tolist(), counts=dict(Counter(kind)))


def attribution(v,m):
    with (OUT/"events.csv").open() as f:
        events = list(csv.DictReader(f))
    with (OUT/"targets.csv").open() as f:
        targets = {r["token"]:r for r in csv.DictReader(f)}
    chosen = m[ROW,v["selected"]]
    eq([int(r["index"]) for r in events],np.flatnonzero((chosen[:,:2]==0).any(1)))
    summary, detail = [], []
    for name,j,head in [("NC",1,"C"),("DAC",0,"R")]:
        rows = []
        for r in events:
            if float(r[name])!=0:
                continue
            i = int(r["index"])
            k = int(r["winner"])
            assert v["tokens"][i]==r["token"] and k==v["selected"][i]
            train = int(r["train_"+head])
            assert train==v["y"][i,k,j]
            if name=="NC":
                assert r["open_agent_hit"]==r["open_same_hit"] and r["sparse_agent_hit"]==r["sparse_same_hit"]
                dense, sparse = int(r["open_agent_hit"]),int(r["sparse_agent_hit"])
                if train:
                    assert r["token"] in targets
            else:
                dense, sparse = int(float(r["open_DAC"])==0),int(r["sparse_offroad"])
            assert dense>=sparse
            case = ("label_unsafe" if not train else "tracking" if not dense else
                    "sampling" if not sparse else "definition_or_coverage")
            p = 1/(1+np.exp(-float(v["z_safe"][i,k,j])))
            rows.append(dict(metric=name,index=i,token=r["token"],winner=k,train_pass=train,
                             open41_pass=1-dense,open_sparse_pass=1-sparse,official=0,
                             case=case,p=p,has_safe=int((m[i,:,:2]==1).all(1).any())))
        detail.extend(rows)
        for train in [1,0]:
            for free in [0,1]:
                part = [r for r in rows if r["train_pass"]==train and r["open41_pass"]==free]
                summary.append(dict(metric=name,train_pass=train,open41_pass=free,official=0,
                                    n=len(part),share=len(part)/len(rows),
                                    sparse_bad=sum(not r["open_sparse_pass"] for r in part),
                                    p_ge_099=sum(r["p"]>=.99 for r in part),has_safe=sum(r["has_safe"] for r in part)))
    csv_out("cross.csv",summary)
    csv_out("attribution.csv",detail)


def run(v,m,terms):
    attribution(v,m)
    calibration(v,m)
    data = pairs(v,m,terms)
    print(data["zero"],data["paired"],data["counts"])
    save("diagnostics.json",data)
