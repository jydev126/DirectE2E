"""Build importable replay shards in a private staging directory, never enqueue or publish."""
import sys
import time
from pathlib import Path
from env.e2e.frozen64_common import OUT, BASE, I, names, np, eq, read, digest, gated, atomic_json
from env.evaluation.research_export import write_shard, V2
from env.evaluation.research_import import physical
from env.evaluation.research_store import CAND

ROOT=OUT/'replay'


def export(name,split,label,arrays,cache,definitions):
    model={'V4':'v4','V5-C':'v5c'}[name]
    run=f'frozen64-{model}-{label}'
    proof=manifest[name]
    count=len(arrays['tokens'])
    assert len(set(arrays['tokens']))==count
    k=64 if 'candidates' in arrays else 0
    if k:
        eq(arrays['prediction'],arrays['candidates'][np.arange(count),arrays['selected']])
    for key,v in arrays.items():
        if key in CAND:
            assert v.shape==(count,k)
        if not key.startswith('scene_') and key not in ['tokens','logs']:
            assert np.isfinite(v).all()
    part=write_shard(ROOT/'parts'/run,0,**arrays)
    # Same spec as research_export.finish, using hashes already verified at the gate.
    marker=dict(run_id=run,model=model,split=split,method=label,metric_cache=cache,
        code=digest(__file__),checkpoint=proof['checkpoint'],checkpoint_sha256=proof['lock']['sha256'],
        config=proof['config'],config_sha256=proof['lock'].get('config_sha256',proof['lock']['config']),
        epoch=proof['lock']['epoch'],weight='ema',frames=count,pool_id=f'frozen64-{model}-{split}',
        definitions=definitions,parts=[part],protocol='v1.1' if split=='val' else 'v2_one_stage')
    path=ROOT/split/(run+'.json')
    if path.exists():
        assert read(path)==marker
    else:
        atomic_json(path,marker)
    print(run,count,part['sha256'])


def selected(d,sel,v):
    raw=d['metrics'][I,sel].astype(float)
    same=sel==d['sel']
    raw[same,6]=d['ref'][same]
    return dict(tokens=d['tokens'],logs=d['logs'],selected=sel,original_selected=d['sel'],
                prediction=d['poses'][I,sel],v1=raw,**{'scene_'+k:v[:,i] for i,k in enumerate(V2)})


def baseline():
    for j,d in enumerate(ds):
        n=d['name']
        arrays=selected(d,d['sel'],b['v2'][j])
        physical(dict(score=d['score'],z_safe=d['z'],z_im=d['im']),d['sel'],arrays)
        with np.load(OUT/n/'candidate_metrics.npz') as z:
            eq(z['token'],d['tokens'])
            arrays.update({k:z[k] for k in ['true_rank','I_rank','S_rank','noR_rank','safe','ade']})
        arrays.update(candidates=d['poses'],all_v1=d['metrics'])
        export(n,'navtest','pool',arrays,cache,dict(safe='NC DAC TTC DDC all 1',true_rank='PDMS descending midrank'))
    path=BASE/'navsim_v4_kinematic/epoch_8'
    z=dict(np.load(OUT/'val.npz'))
    info=read(path/'official.json')
    assert digest(path/'candidates.npz')==info['candidates_sha256'] and digest(path/'official.npz')==info['sha256']
    with np.load(path/'candidates.npz') as c, np.load(path/'official.npz') as v:
        eq(z['token'],c['tokens'])
        eq(z['token'],v['tokens'])
        poses=c['poses']
        sel=c['selected']
        arrays=dict(tokens=c['tokens'],logs=z['log_name'],prediction=poses[np.arange(len(sel)),sel],
                    selected=sel,candidates=poses,all_v1=v['metrics'],ade=c['ade'])
        physical(c,sel,arrays)
        export('V4','val','road',arrays,'work_dirs/navsim/metric_cache_navtrain',dict(y='original R C H geometry'))


def policies():
    if '--wait' in sys.argv:
        for _ in range(720):
            if (OUT/'inertial.json').exists():
                break
            time.sleep(5)
    with np.load(OUT/'policies.npz') as z:
        eq(z['tokens'],b['tokens'])
        eq([k.lower() for k in z['metrics']],V2)
        for j,d in enumerate(ds):
            for k,lam in enumerate(z['lambdas']):
                if k==0:
                    eq(z['selected'][j,:,k],d['sel'])
                    continue
                sel=z['selected'][j,:,k]
                arrays=selected(d,sel,z['v2'][j,k])
                export(d['name'],'navtest',f'inertia-{lam:g}',arrays,cache,
                       dict(lam=float(lam),reference='pool',precision='original FP32 winner, alternatives at stored precision'))


if __name__=='__main__':
    manifest=read(OUT/'manifest.json')
    cache=manifest['cache_v2']['binding']
    ds,b=gated()
    if '--policies' not in sys.argv:
        baseline()
    policies()
