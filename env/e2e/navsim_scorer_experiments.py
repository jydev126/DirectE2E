"""Validation-only scorer calibration, frozen test inference, and paired diagnosis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import expit, logsumexp

NAMES = ['NC','DAC','EP','TTC','Comfort','DDC','PDMS']
FIELDS = ['no_at_fault_collisions','drivable_area_compliance','ego_progress',
          'time_to_collision_within_bound','comfort','driving_direction_compliance','score']
BASE = dict(w_nc=1., w_dac=1., w_ddc=1., w_ttc=5., w_ep=5., w_comf=2., w_im=.01,
            w_corr=.2, gate=[0.,0.,0.,0.])
IM_WEIGHTS = [0., .01, .03, .1, .3, 1.]
GATES = [[0.,0.,0.,0.], [.8,.8,0.,0.], [.9,.9,0.,0.], [.95,.95,.8,0.], [.98,.98,.9,.9]]
WEIGHTS = dict(w_nc=[1.,2.,4.],w_dac=[1.,2.,4.],w_ddc=[1.,.5,.25,0.],w_ttc=[5.,2.,10.],w_im=IM_WEIGHTS)


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def score(q,log_im,cfg):
    inner=(cfg['w_ep']*q[...,3]+cfg['w_ttc']*q[...,2]+cfg['w_comf']*q[...,4])/(cfg['w_ep']+cfg['w_ttc']+cfg['w_comf'])
    return (cfg['w_nc']*np.log(q[...,0]+1e-6)+cfg['w_dac']*np.log(q[...,1]+1e-6)
            +cfg['w_ddc']*np.log(q[...,5]+1e-6)+np.log(inner+1e-6)
            +cfg['w_im']*log_im+cfg['w_corr']*np.minimum(log_im+4.,0.))


def choose(q,log_im,cfg):
    sc=score(q,log_im,cfg)
    gate=(q[..., [0,1,2,5]] >= np.array(cfg['gate'])).all(-1)
    fallback=~gate.any(-1)
    gate[fallback]=True
    idx=np.where(gate,sc,-np.inf).argmax(-1)
    return idx,fallback


def metrics_summary(metrics,idx):
    m=metrics[np.arange(len(idx)),idx].astype(np.float64)
    return {k:float(m[:,i].mean()) for i,k in enumerate(NAMES)}


def platt(z,y):
    from scipy.optimize import minimize
    out=[]
    for d in range(6):
        x=z[...,d].reshape(-1).astype(np.float64);t=y[...,d].reshape(-1).astype(np.float64)
        def loss(v):
            s=v[0]*x+v[1];diff=expit(s)-t
            return np.mean(np.logaddexp(0,s)-t*s),np.array([(diff*x).mean(),diff.mean()])
        res=minimize(loss,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.05,5.),(-5.,5.)],options={'maxiter':100,'ftol':1e-11})
        if not np.isfinite(res.x).all() or not res.success:raise RuntimeError(str(res))
        out.append(res.x)
    return np.asarray(out)


def apply_platt(z,ab):
    return expit(z*np.asarray(ab)[:,0]+np.asarray(ab)[:,1])


def search(q,im,m,initial,dimensions,rounds=2):
    best=dict(initial);history=[]
    def value(c):
        idx,fb=choose(q,im,c)
        return float(m[np.arange(len(idx)),idx,6].mean()),int(fb.sum())
    bestv,_=value(best)
    for _ in range(rounds):
        improved=False
        for key,values in dimensions.items():
            for val in values:
                trial={**best,key:val};v,fb=value(trial)
                history.append(dict(config=trial,pdms=v,fallback=fb))
                if v > bestv+1e-10:
                    best,bestv=trial,v;improved=True
        if not improved:break
    return best,history


def fit(args):
    # This stage has no test-table argument and never reads navtest metrics.
    t0=time.perf_counter();v=np.load(args.validation)
    z=v['z_safe'].astype(np.float64);im=v['z_im'].astype(np.float64);im-=logsumexp(im,axis=1,keepdims=True)
    m=v['metrics'];q=expit(z);logs=v['log_names']
    unique=sorted(set(logs.tolist()));fold_map={x:i%5 for i,x in enumerate(unique)}
    folds=np.array([fold_map[x] for x in logs]);truth=m[..., [0,1,3,2,4,5]]
    q_oof=np.empty_like(q);fits=[]
    for f in range(5):
        train=folds!=f;test=~train
        assert not set(logs[train]) & set(logs[test])
        ab=platt(z[train],truth[train]);q_oof[test]=apply_platt(z[test],ab)
        fits.append(dict(fold=f,fit_samples=int(train.sum()),heldout_samples=int(test.sum()),ab=ab.tolist()))
        print(f'[fit] log fold {f} complete',flush=True)
    im_cfg,im_hist=search(q,im,m,BASE,{'w_im':IM_WEIGHTS},rounds=1)
    gate_cfg,gate_hist=search(q,im,m,BASE,{'gate':GATES},rounds=1)
    weight_cfg,weight_hist=search(q,im,m,BASE,WEIGHTS)
    combo_cfg,combo_hist=search(q_oof,im,m,BASE,{**WEIGHTS,'gate':GATES})
    final_ab=platt(z,truth)
    configs={'expected_pdms':BASE,'imi_joint':im_cfg,'gate_only':gate_cfg,
             'weights_only':weight_cfg,'platt_only':BASE,'safety_calibrated':combo_cfg,
             'safety_calibrated_no_gate':{**combo_cfg,'gate':[0.,0.,0.,0.]},
             'gate_fixed_09':{**BASE,'gate':[.9,.9,0.,0.]}}
    vals={}
    for name,c in configs.items():
        qq=q_oof if name.startswith('safety_calibrated') or name=='platt_only' else q
        idx,fb=choose(qq,im,c);vals[name]={**metrics_summary(m,idx),'fallback_count':int(fb.sum())}
    # All-infeasible candidates must recover the ungated argmax.
    impossible={**BASE,'gate':[2.,2.,2.,2.]}
    assert np.array_equal(choose(q[:2],im[:2],impossible)[0],score(q[:2],im[:2],BASE).argmax(-1))
    result=dict(protocol='rules selected on navtrain-val only; Platt OOF by log; refit all validation, freeze for navtest',
                validation_sha256=digest(args.validation),source_sha256=digest(__file__),test_metrics_accessed=False,
                validation_samples=len(z),validation_logs=len(unique),folds=fits,platt_ab=final_ab.tolist(),
                configurations=configs,validation=vals,search_space=dict(imi=IM_WEIGHTS,weights=WEIGHTS,gates=GATES),
                search=dict(imi=im_hist,gate=gate_hist,weights=weight_hist,combined=combo_hist),
                seconds=time.perf_counter()-t0)
    write_json(args.out,result)
    print(json.dumps(dict(configurations=configs,validation=vals,seconds=result['seconds'])),flush=True)


def bootstrap(delta,logs,seed=0,repeats=5000):
    unique,ids=np.unique(logs,return_inverse=True)
    sums=np.bincount(ids,weights=delta);counts=np.bincount(ids)
    rng=np.random.default_rng(seed);picks=rng.integers(len(unique),size=(repeats,len(unique)))
    vals=sums[picks].sum(-1)/counts[picks].sum(-1)
    return dict(mean=float(delta.mean()),ci95=np.quantile(vals,[.025,.975]).tolist(),logs=len(unique),resamples=repeats)


def metadata(args):
    import yaml
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter,SensorConfig
    path=Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    cfg={k:v for k,v in yaml.safe_load(path.read_text()).items() if not k.startswith('_')}
    loader=SceneLoader(Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/test',None,SceneFilter(**cfg),SensorConfig.build_no_sensors())
    tokens=sorted(loader.tokens);logs=[];targets=[];ego=[]
    for tok in tokens:
        frames=loader.scene_frames_dicts[tok];logs.append(frames[3]['log_name'])
        scene=loader.get_scene_from_token(tok)
        targets.append(scene.get_future_trajectory(num_trajectory_frames=8).poses)
        inp=loader.get_agent_input_from_token(tok);ego.append(inp.ego_statuses[-1].ego_velocity)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out,tokens=np.array(tokens),log_names=np.array(logs),target=np.stack(targets),velocity=np.stack(ego))
    print(json.dumps(dict(samples=len(tokens),logs=len(set(logs)))),flush=True)


def evaluate(args):
    t0=time.perf_counter();rule=json.loads(args.rules.read_text());table=np.load(args.test);meta=np.load(args.metadata)
    assert np.array_equal(table['tokens'],meta['tokens'])
    z=table['z_safe'].astype(np.float64);im=table['z_im'].astype(np.float64);im-=logsumexp(im,axis=1,keepdims=True)
    q=expit(z);m=table['metrics'];rows=np.arange(len(z));base=table['selected'].astype(int)
    expected,_=choose(q,im,BASE)
    if not np.array_equal(base,expected):raise ValueError(f'Baseline formula differs on {(base!=expected).sum()} tokens')
    names=['imi_joint'] if args.experiment=='imi' else ['gate_only','gate_fixed_09','weights_only','platt_only','safety_calibrated_no_gate','safety_calibrated']
    qq=apply_platt(z,rule['platt_ab']);out={};chosen={}
    for name in ['expected_pdms',*names]:
        idx,fb=choose(qq if name.startswith('safety_calibrated') or name=='platt_only' else q,im,rule['configurations'][name])
        delta=m[rows,idx,6]-m[rows,base,6]
        out[name]={**metrics_summary(m,idx),'changed':int((idx!=base).sum()),'fallback':int(fb.sum()),
                   'better':int((delta>1e-6).sum()),'worse':int((delta < -1e-6).sum()),
                   'paired_log_bootstrap':bootstrap(delta,meta['log_names'])}
        chosen[name]=idx
        print(json.dumps(dict(experiment=name,**out[name])),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez(args.out/'choices.npz',tokens=table['tokens'],**chosen)
    write_json(args.out/'results.json',dict(samples=len(z),rules_sha256=digest(args.rules),test_sha256=digest(args.test),
        source_sha256=digest(__file__),variants=out,seconds=time.perf_counter()-t0))
    if args.cache_dir:
        key='imi_joint' if args.experiment=='imi' else 'safety_calibrated'
        verify_choices(args.test,args.out/'choices.npz',key,args.cache_dir,args.out/'official',args.workers)


def _official_one(item):
    from dataclasses import asdict
    import lzma,pickle
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    tok,path,poses=item
    with lzma.open(path,'rb') as f:cache=pickle.load(f)
    sampling=TrajectorySampling(time_horizon=4.,interval_length=.1)
    result=pdm_score(metric_cache=cache,model_trajectory=Trajectory(poses=poses),future_sampling=sampling,
                     simulator=PDMSimulator(sampling),scorer=PDMScorer(sampling,PDMScorerConfig()))
    return dict(token=tok,valid=True,**asdict(result))


def verify_choices(table_path,choices_path,key,cache_dir,out,workers):
    from navsim.common.dataloader import MetricCacheLoader
    t0=time.perf_counter();table=np.load(table_path);choices=np.load(choices_path)
    assert np.array_equal(table['tokens'],choices['tokens'])
    idx=choices[key].astype(int);n=len(idx)
    assert idx.min()>=0 and idx.max()<64 and len(np.unique(table['tokens']))==n
    poses=table['poses64'][np.arange(n),idx];expected=table['metrics'][np.arange(n),idx]
    caches=MetricCacheLoader(cache_dir).metric_cache_paths
    work=[(str(tok),str(caches[str(tok)]),p) for tok,p in zip(table['tokens'],poses,strict=True)]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,row in enumerate(pool.map(_official_one,work,chunksize=16)):
            assert row['token']==table['tokens'][i]
            rows.append(row)
            if (i+1)%1000==0 or i+1==n:print(f'[official {key}] {i+1}/{n} seconds={time.perf_counter()-t0:.1f}',flush=True)
    actual=np.array([[r[k] for k in FIELDS] for r in rows]);error=float(np.abs(actual-expected).max())
    if not np.isfinite(actual).all() or error>=1e-5:raise ValueError(f'Official table exactness failed {error}')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'navtest.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['token','valid',*FIELDS]);w.writeheader();w.writerows(rows)
        w.writerow(dict(token='average',valid=True,**{k:float(actual[:,i].mean()) for i,k in enumerate(FIELDS)}))
    np.savez(out/'selected_trajectories.npz',tokens=table['tokens'],selected=idx,poses=poses)
    summary=dict(samples=n,valid=n,metrics={k:float(actual[:,i].mean()) for i,k in enumerate(NAMES)},
                 max_table_error=error,table_sha256=digest(table_path),choices_sha256=digest(choices_path),
                 key=key,seconds=time.perf_counter()-t0,all_original_candidates=True)
    write_json(out/'verified.json',summary);print(json.dumps(summary),flush=True)


def verify(args):
    verify_choices(args.test,args.choices,args.key,args.cache_dir,args.out,args.workers)


def compare(args):
    base=np.load(args.base);depth=np.load(args.depth);meta=np.load(args.metadata)
    assert np.array_equal(base['tokens'],depth['tokens']) and np.array_equal(depth['tokens'],meta['tokens'])
    rows=np.arange(len(meta['tokens']));res={};selected={};oracles={};regrets={}
    for name,t in [('base',base),('depth',depth)]:
        m=t['metrics'].astype(np.float64);idx=t['selected'].astype(int);sel=m[rows,idx];selected[name]=sel
        oracle=m[...,6].max(-1);oracles[name]=oracle;regrets[name]=oracle-sel[:,6]
        q=expit(t['z_safe'].astype(np.float64));truth=m[..., [0,1,3,2,4,5]]
        ade=np.linalg.norm(t['poses64'][...,:2]-meta['target'][:,None,:,:2],axis=-1).mean(-1)
        selected_ade=ade[rows,idx];bestade=ade.min(-1)
        predscore=score(q,t['z_im']-logsumexp(t['z_im'],axis=1,keepdims=True),BASE)
        p=q[...,0]*q[...,1]*(5*q[...,3]+5*q[...,2]+2*q[...,4])/12
        # Exact additive loss attribution to official v1 NC*DAC*(5EP+5TTC+2C)/12.
        nc,dac,ep,ttc,comf=sel[:,:5].T
        attrib=np.stack([1-nc,nc*(1-dac),nc*dac*5*(1-ep)/12,nc*dac*5*(1-ttc)/12,nc*dac*2*(1-comf)/12],-1)
        assert np.max(np.abs(attrib.sum(-1)-(1-sel[:,6])))<2e-6
        cal={}
        for j,k in enumerate(['NC','DAC','TTC','EP','Comfort','DDC']):
            cal[k]=dict(pred=float(q[...,j].mean()),actual=float(truth[...,j].mean()),
                        mse=float(np.mean((q[...,j]-truth[...,j])**2)),
                        selected_mse=float(np.mean((q[rows,idx,j]-truth[rows,idx,j])**2)))
        res[name]=dict(selected={k:float(sel[:,i].mean()) for i,k in enumerate(NAMES)},
            oracle=float(oracle.mean()),regret=float(regrets[name].mean()),
            oracle_better_001=int((regrets[name]>.01).sum()),oracle_better_01=int((regrets[name]>.1).sum()),
            selected_ade=float(selected_ade.mean()),minade=float(bestade.mean()),
            imitation_top1=metrics_summary(m,t['z_im'].argmax(-1)),
            exact_lost_score={k:float(attrib[:,i].mean()) for i,k in enumerate(['NC','DAC','EP','TTC','Comfort'])},
            all64_quality=cal,expected_pdms_prediction_mse=float(np.mean((p-m[...,6])**2)),
            safe_candidate_fraction=float(((m[...,0]==1)&(m[...,1]==1)).mean()),
            selected_zero_pdms=int((sel[:,6]==0).sum()))
    delta=selected['depth'][:,6]-selected['base'][:,6]
    res['paired']=dict(bootstrap=bootstrap(delta,meta['log_names']),better=int((delta>1e-6).sum()),
                      worse=int((delta < -1e-6).sum()),equal=int((np.abs(delta)<=1e-6).sum()),
                      oracle_difference=bootstrap(oracles['depth']-oracles['base'],meta['log_names']),
                      regret_difference=bootstrap(regrets['depth']-regrets['base'],meta['log_names']))
    transitions={}
    for j,k in enumerate(NAMES[:-1]):
        b=selected['base'][:,j];d=selected['depth'][:,j]
        transitions[k]=dict(base_bad=int((b<.999).sum()),depth_bad=int((d<.999).sum()),
                            fixed=int(((b<.999)&(d>=.999)).sum()),new=int(((b>=.999)&(d<.999)).sum()))
    res['transitions']=transitions
    speed=np.linalg.norm(meta['velocity'],axis=-1)
    gt=meta['target'];distance=np.linalg.norm(np.diff(np.concatenate([np.zeros((len(gt),1,2)),gt[...,:2]],1),axis=1),axis=-1).sum(-1)
    slices={'stopped':distance<1.,'slow':(distance>=1)&(speed<5), 'fast':speed>=10,
            'turn':np.abs(gt[:,-1,2])>.35,'straight':np.abs(gt[:,-1,2])<=.35}
    res['slices']={}
    for name,mask in slices.items():
        res['slices'][name]=dict(samples=int(mask.sum()),base=float(selected['base'][mask,6].mean()),
                                depth=float(selected['depth'][mask,6].mean()),delta=float(delta[mask].mean()))
    res['samples']=len(rows);res['input_sha256']={k:digest(p) for k,p in [('base',args.base),('depth',args.depth),('metadata',args.metadata)]}
    args.out.mkdir(parents=True,exist_ok=True);write_json(args.out/'comparison.json',res)
    with (args.out/'paired_tokens.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['token','log','base_pdms','depth_pdms','delta','base_oracle','depth_oracle'])
        w.writerows(zip(meta['tokens'],meta['log_names'],selected['base'][:,6],selected['depth'][:,6],delta,oracles['base'],oracles['depth']))
    print(json.dumps({k:v for k,v in res.items() if k not in ['input_sha256']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('fit');a.add_argument('--validation',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('metadata');a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('evaluate')
    for n in ['rules','test','metadata','out']:a.add_argument('--'+n,type=Path,required=True)
    a.add_argument('--experiment',choices=['imi','safety'],required=True)
    a.add_argument('--cache-dir',type=Path);a.add_argument('--workers',type=int,default=12)
    a=sub.add_parser('verify')
    for n in ['test','choices','cache-dir','out']:a.add_argument('--'+n,type=Path,required=True)
    a.add_argument('--key',required=True);a.add_argument('--workers',type=int,default=24)
    a=sub.add_parser('compare')
    for n in ['base','depth','metadata','out']:a.add_argument('--'+n,type=Path,required=True)
    args=p.parse_args();globals()[args.action](args)


if __name__=='__main__':main()
