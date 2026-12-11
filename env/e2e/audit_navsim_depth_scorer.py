"""Audit split isolation, frozen inputs, official scores, selections and device proofs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import yaml
from scipy.special import expit,logsumexp

from env.e2e.navsim_scorer_experiments import BASE,FIELDS,NAMES,apply_platt,choose


def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    args=p.parse_args();r=args.root;w=args.work
    manifest=read(w/'val_manifest.json');val=np.load(r/'val_depth_official.npz')
    rule=read(r/'frozen_rules.json');frozen=read(w/'rules_frozen_before_test.json')
    test=np.load(r/'depth_all64.npz');tokens=test['tokens'];n=len(tokens);rows=np.arange(n)
    assert n==12146 and len(set(tokens))==n
    assert all(np.isfinite(test[k]).all() for k in ['poses64','z_safe','z_im','metrics'])
    assert rule['validation_sha256']==digest(r/'val_depth_official.npz')
    assert frozen['rules_sha256']==digest(r/'frozen_rules.json')
    assert manifest['index_sha256']==digest(args.index)
    assert np.array_equal(val['tokens'],np.array([x['token'] for x in manifest['records']]))
    with sqlite3.connect(args.index.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        train={x[0] for x in db.execute("SELECT token FROM scenes WHERE split='train'")}
        full_val={x[0] for x in db.execute("SELECT token FROM scenes WHERE split='val'")}
    assert set(val['tokens'])<=full_val and not set(val['tokens'])&train and not set(val['tokens'])&set(tokens)
    official=Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec=yaml.safe_load(official.read_text());assert set(tokens)==set(spec['tokens'])
    assert not set(val['log_names'])&set(spec['log_names'])
    q=expit(test['z_safe'].astype(np.float64));im=test['z_im'].astype(np.float64);im-=logsumexp(im,axis=1,keepdims=True)
    baseline,_=choose(q,im,BASE);assert np.array_equal(baseline,test['selected'])
    qq=apply_platt(test['z_safe'],rule['platt_ab']);evaluations={};score_precision={}
    for experiment,key in [('imi','imi_joint'),('safety','safety_calibrated'),('drivor','selected')]:
        d=r/experiment
        c=np.load(d/('rerank.npz' if experiment=='drivor' else 'choices.npz'))
        assert np.array_equal(c['tokens'],tokens)
        idx=c[key].astype(int);assert idx.min()>=0 and idx.max()<64
        if experiment=='drivor':
            assert c['z'].shape==(n,64,6) and np.isfinite(c['z']).all()
            zq=expit(c['z'].astype(np.float64));score=np.log(zq[...,0])+np.log(zq[...,1])+np.log(5*zq[...,2]+5*zq[...,3]+2*zq[...,4])
            # Keep the actual PPU float32 decision. A float64 recomputation can
            # reverse near ties; it must reproduce scores within rounding error.
            assert np.array_equal(c['score'].argmax(-1),idx)
            err=float(np.abs(score-c['score']).max());regret=float((score.max(-1)-score[rows,idx]).max())
            assert err<2e-6 and regret<2e-6
            score_precision=dict(float64_max_error=err,worst_rounding_tie_regret=regret,
                float64_argmax_near_ties=int((score.argmax(-1)!=idx).sum()),saved_ppu_argmax_exact=True)
        else:
            pred,_=choose(q if experiment=='imi' else qq,im,rule['configurations'][key]);assert np.array_equal(pred,idx)
            assert read(d/'results.json')['rules_sha256']==digest(r/'frozen_rules.json')
        verified=read(d/'official/verified.json')
        assert verified['valid']==verified['samples']==n and verified['max_table_error']<1e-5
        assert verified['table_sha256']==digest(r/'depth_all64.npz')
        assert verified['choices_sha256']==digest(d/('rerank.npz' if experiment=='drivor' else 'choices.npz'))
        saved=np.load(d/'official/selected_trajectories.npz')
        assert np.array_equal(saved['tokens'],tokens) and np.array_equal(saved['selected'],idx)
        assert np.array_equal(saved['poses'],test['poses64'][rows,idx])
        with (d/'official/navtest.csv').open() as f:data=list(csv.DictReader(f))
        assert len(data)==n+1 and len({x['token'] for x in data})==n+1
        assert data[-1]['token']=='average' and all(x['valid']=='True' for x in data)
        assert [x['token'] for x in data[:-1]]==tokens.tolist()
        actual=np.array([[float(row[k]) for k in FIELDS] for row in data[:-1]])
        assert np.isfinite(actual).all()
        for j,k in enumerate(FIELDS):
            assert abs(actual[:,j].mean()-float(data[-1][k]))<1e-10
            assert abs(actual[:,j].mean()-verified['metrics'][NAMES[j]])<1e-10
        evaluations[experiment]=dict(samples=n,all_finite=True,selected_candidates_unchanged=True,
                                     independent_official_max_error=verified['max_table_error'],pdms=verified['metrics']['PDMS'])
    proofs={}
    for name in ['val_inference','drivor']:
        proofs[name]=[]
        for rank in range(4):
            data=read(r/name/f'device_rank{rank}.json');data=data.get('proof',data)
            nodes=set(data['actual_device_nodes'])
            assert nodes and nodes<={f'/dev/alixpu_ppu{i}' for i in [4,5,6,7]} and data['physical_guard']
            proofs[name].append(sorted(nodes))
    gate=read(r/'drivor_smoke/device_rank0.json')['gate']
    assert gate['native_logits_max_error']==gate['native_score_max_error']==gate['input_poses_max_error']==0
    assert gate['cpu_scorer_logits_max_error']<2e-4 and gate['permutation_logits_max_error']<2e-4
    for name in ['base','depth']:
        data=np.load(r/'val_inference'/f'val_{name}.npz')
        assert np.array_equal(data['tokens'],val['tokens']) and np.isfinite(data['depth_stats']).all()
    base=np.load(r/'val_inference/val_base.npz');depth=np.load(r/'val_inference/val_depth.npz')
    assert np.array_equal(base['depth_stats'][:,0],depth['depth_stats'][:,0])
    assert np.array_equal(base['target'],depth['target'])
    identity=read(r/'val_inference/verified.json')['identity']
    for d in identity.values():assert digest(d['checkpoint'])==d['sha256']
    result=dict(passed=True,validation_samples=len(val['tokens']),validation_logs=len(set(val['log_names'])),
                 test_samples=n,train_overlap=0,test_overlap=0,test_log_overlap=0,
                 frozen_rules_sha256=digest(r/'frozen_rules.json'),evaluations=evaluations,devices=proofs,
                 numerical_gate=gate,score_precision=score_precision,
                 checkpoint_identity_verified=True,source_sha256=digest(__file__))
    (r/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
