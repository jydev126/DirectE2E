"""Shared frozen navtest reader. Pin the previous server-side attribution routine."""
import importlib.util
from pathlib import Path
import numpy as np
from env.e2e.listwise_cache import atomic_json, read, identity, digest, METRICS

BASE = Path('eval_results/e2e')
OUT = BASE/'frozen64'
WORK = Path('work_dirs/e2e/frozen64')
META = BASE/'navsim_depth_scorer/navtest_metadata.npz'
SRC = BASE/'navsim_v5c_scratch/navtest/road_audit/attribution.py'
assert digest(SRC) == 'c14893f962e5746e836e947fda2fdc84ea8aac0ce6e9ad1d25daff14761c82c0'
spec = importlib.util.spec_from_file_location('audit', SRC)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
N, I, eq = a.N, a.IDX, a.EQ
names = ['V4', 'V5-C']
lams = np.array([0,.002,.005,.01,.02,.05,.1,.2,.5,1.])


def save(path, **kw):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f, **kw)
    tmp.replace(path)


def models():
    ds = [a.load(n) for n in names]
    for key in ['tokens','logs']:
        eq(ds[0][key],ds[1][key])
    return ds


def gated():
    proof = read(OUT/'manifest.json')
    assert digest(OUT/'baseline.npz') == proof['baseline']
    ds = models()
    for d in ds:
        m = proof[d['name']]
        assert m['protocol'] == d['protocol'] and m['oracle'] == d['oracle_sha']
    return ds, dict(np.load(OUT/'baseline.npz'))


def bootstrap(logs):
    groups, g = np.unique(logs,return_inverse=True)
    n = len(groups)
    w = np.random.default_rng(0).multinomial(n,np.ones(n)/n,size=10000).astype(float)
    def estimate(x, denom=None):
        x = np.asarray(x,float)
        if denom is None:
            denom = np.isfinite(x)
        count = np.bincount(g,denom,minlength=n)
        sums = np.bincount(g,np.nan_to_num(x),minlength=n)
        den = w@count
        ci = np.quantile((w@sums)[den>0]/den[den>0],[.025,.975]).tolist() if count.sum() else []
        return dict(sum=float(sums.sum()),n=int(count.sum()),mean=float(sums.sum()/count.sum()) if count.sum() else None,ci95=ci)
    return estimate
