"""Independent validation of rankings, slice outputs, special cases and source bindings."""
import csv
from time import perf_counter
from pathlib import Path

import numpy as np
from common import OUT, ROOT, N, NAMES, digest, eq, load_frozen, read, save
from operators import project, progress


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def test_projection():
    line = np.zeros((1,8,3))
    line[0,:,0] = np.arange(1,9)
    p = np.repeat(line[:,None],7,axis=1)
    p[0,1,:,0] *= -1
    p[0,2,:,0] *= 2
    p[0,3,:,1] = np.tile([-1.,1.],4)
    p[0,4,3:,1] = 4.
    p[0,5,4:,2] = np.pi/2
    p[0,6,-1,0] = 2.
    d,s,_ = project(line,p)
    eq(d,[8])
    eq(s,[[8,0,8,8,3,4,2]])
    eq(progress(d,s,1.),s/8)
    eq(progress(d/4,s,1.),1.)
    eq(project(np.zeros_like(line),p)[1],0.)
    bend = line.copy()
    bend[0,4:,0] = 4
    bend[0,4:,1] = np.arange(1,5)
    bend[0,4:,2] = np.pi/2
    eq(project(bend,bend[:,None])[1],8.)


def independent(v,dp,gt,row):
    # Stable log probabilities in another form, sorting for Top-K rather than partition.
    weights = np.array([1.5,1.5,.5])
    t = [float(row[k]) for k in ("T_R","T_C","T_H")]
    z = v["z_safe"].astype(float)/t
    safety = (np.log(1/(1+np.exp(-z)))*weights).sum(-1)
    im = v["z_im"].astype(float)
    shifted = .1*(im-im.max(1,keepdims=True))
    op = row["op"]
    if op=="A2c":
        k = int(row["K"])
        std = np.sort(im)[:,-k:].std(1,keepdims=True)
        shifted /= np.maximum(float(row["std_floor"]),std)
    if op in ("A2a","A2c"):
        b = float(row["B"])
        shifted = b*np.tanh(shifted/b)
    if op=="A2b":
        shifted /= float(row["T_I"])
    score = safety+shifted-.02*v["jerk_norm"].astype(float)
    if float(row["w_P"]):
        use = gt>2
        score[use] -= float(row["w_P"])*np.maximum(0,1-dp[use]/(gt[use,None]*float(row["rho"])))
    return score.argmax(1)


def main():
    start = perf_counter()
    test_projection()
    v,m,geo,info = load_frozen()
    meta = read(OUT/"results.json")
    assert digest(OUT/"assets.json")==meta["assets"] and digest(OUT/"targets.csv")==meta["targets"]
    assets = read(OUT/"assets.json")
    for name,path in [("context","context.npz"),("events","events.csv")]:
        assert digest(OUT/path)==assets[name]
    for path,sha in assets["source"].items():
        assert digest(path)==sha
    for file,sha in meta["source"].items():
        assert digest(Path(__file__).with_name(file))==sha
    with np.load(OUT/"context.npz") as c, np.load(OUT/"progress.npz") as p, np.load(OUT/"selections.npz") as f:
        for z in (p,f,c):
            eq(z["tokens"],v["tokens"])
        d,dp = p["d_gt"],p["d_pred"]
        eq(d,np.linalg.norm(np.diff(c["gt_traj"][...,:2].astype(float),axis=1,prepend=0),axis=-1).cumsum(1)[:,-1])
        folds = f["fold"]
        assert len(set(zip(c["logs"],folds)))==214
        choices = f["choices"]
        eq(choices[0], v["selected"])
        for key,sel in meta["summary"].items():
            if "ids" in sel:
                eq(f[key],choices[np.array(sel["ids"])[folds],np.arange(N)])
            else:
                eq(f[key],choices[sel["params"]["id"]])
    masks = dict(all=d>=0,still=d<=2,moving=d>2,near_stop=d<=.5)
    grid = rows("grid.csv")
    assert len(grid)==len(choices)*len(masks)==meta["grid_size"]*len(masks)
    master = [r for r in grid if r["slice"]=="all"]
    assert len({tuple(row[k] for k in ("T_R","T_C","T_H","op","K","B","T_I","rho","w_P")) for row in master})==len(master)
    ids = set(meta["winners"][0].values())|set(range(11))|{len(choices)-1}
    for i in ids:
        eq(independent(v,dp,d,master[i]),choices[i])
    for name,mask in masks.items():
        part = [r for r in grid if r["slice"]==name]
        eq([int(r["id"]) for r in part],np.arange(len(choices)))
        eq([int(r["n"]) for r in part],mask.sum())
        exp = np.array([[float(r[k]) for k in NAMES+["zero","NC0","DAC0"]] for r in part])
        # Reconstruct all seven means from separate metric arrays.
        idx = np.flatnonzero(mask)
        agg = np.empty_like(exp)
        for j in range(0,len(choices),128):
            block = choices[j:j+128,mask]
            for k in range(7):
                x = m[:,:,k][idx,block]
                agg[j:j+len(block),k] = x.sum(axis=1,dtype=float)/len(idx)
                if k in (0,1,6):
                    agg[j:j+len(block),{6:7,0:8,1:9}[k]] = (x==0).sum(1)
        np.testing.assert_allclose(agg,exp,rtol=0,atol=1e-12)
        if name=="all":
            for key in ("A4-deploy","A4-ceiling"):
                ok = np.array([r["op"]!="native" and int(r["privileged"])==int(key=="A4-ceiling")
                               and int(r["full_grid"]) for r in master],dtype=bool)
                assert meta["winners"][0][key]==np.where(ok,agg[:,6],-1.).argmax()
        print("validated",name,len(idx),len(part))
    for head in "RCH":
        for scope,size in [("pool",N*64),("winner",N)]:
            bins = [r for r in rows("calibration.csv") if r["scope"]==scope and r["head"]==head]
            assert len(bins)==8 and sum(int(r["n"]) for r in bins)==size
            for r in bins:
                if int(r["n"]):
                    assert abs(float(r["pass_rate"])+float(r["fail_rate"])-1)<1e-12
    for row in rows("pairs.csv"):
        i,k = int(row["index"]), int(row["safe"])
        assert m[i,v["selected"][i],6]==0 and (m[i,k,:2]==1).all()
        assert m[i,k,6]==m[i,(m[i,:,:2]==1).all(1),6].max()
        assert abs(float(row["delta_total"])-sum(float(row["delta_"+h]) for h in "RCHIJ"))<1e-10
    proof = dict(policies=len(master),slices=len(grid),independent_argmax_ids=sorted(ids),
                 matched_A0=N,seconds=perf_counter()-start,
                 files={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.suffix in (".csv",".json",".npz")
                        and p.name!="checks.json"},script=digest(__file__))
    save("checks.json",proof)
    print("passed",proof["seconds"])


if __name__ == "__main__":
    main()
