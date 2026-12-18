"""E2 validation. Preserve actual exported V4 labels. Supplemental CPU V5-C replay is separate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import time
import torch
from scipy.special import expit
from env.e2e.frozen64_common import BASE, OUT, WORK, METRICS, eq, np, read, digest, save, atomic_json, bootstrap
from env.e2e.v5c_common import planner_type
from env.e2e.v5c_train import PackedDataset, build
from env.e2e.v5b_val import merge_shards
from env.e2e.v4_data import V4Dataset

VAL=BASE/'navsim_v4_kinematic/epoch_8'
cfg=read('configs/e2e/navsim_v4_kinematic.json')


def confusion(y,dac,r,im,sel,logs):
    i=np.arange(len(sel))
    chosen=np.arange(64)==sel[:,None]
    order=np.lexsort((~chosen,-im),axis=1)
    top=order.argsort(1)<5
    masks=dict(all=r>=0,I5=top,selected=chosen,selected_bad=chosen&~dac)
    for t in [.9,.95,.97,.99]:
        masks[f'bad_R{t}']=~dac&(r>=t)
        masks[f'selected_bad_R{t}']=chosen&~dac&(r>=t)
    boot=bootstrap(logs)
    summary={}
    for name,m in masks.items():
        matrix=[int((m&g&h).sum()) for g,h in [(y,dac),(~y,dac),(y,~dac),(~y,~dac)]]
        summary[name]=dict(matrix=matrix,mismatch_given_bad=boot((y&m&~dac).sum(1),(m&~dac).sum(1)))
    return summary


def replay(data,idx,layer):
    from directe2e_heads.navsim_v4_planner_head import road_distance
    labs=[]
    for j in idx:
        row=int(data.rows[j])
        sdf,valid=data.road_shard(row//256)
        labs.append(dict(sdf=sdf[row%256].astype('f'),has_valid_map=bool(valid[row%256])))
    labels=torch.utils.data.default_collate(labs)
    dis,valid=road_distance(layer['traj_20'],labels)
    steps=dis.masked_fill(~valid,torch.inf).amin(-1).numpy()
    return steps,(~valid).sum((2,3)).numpy()


def interpolate(eq, w, controls, einsum=torch.einsum):
    # Mirror v4b_plateau_margin.py for the two TF32 contractions alone.
    def tf32(x):
        bits=x.contiguous().view(torch.int32)
        return ((bits+4096)&-8192).view(torch.float32)
    assert eq=='st,bkt->bks'
    return einsum(eq,tf32(w),tf32(controls))


def v4():
    info=read(VAL/'official.json')
    geom=read(VAL/'geometry.json')
    assert digest(VAL/'official.npz')==info['sha256']
    assert info['checkpoint_sha256']==geom['checkpoint_sha256']==read(VAL.parent/'navtest/epoch_8/lock.json')['sha256']
    assert digest(VAL/'candidates.npz')==geom['candidates_sha256']==info['candidates_sha256']
    data=V4Dataset(cfg,'val')
    with np.load(VAL/'candidates.npz') as z, np.load(VAL/'official.npz') as m:
        eq(m['tokens'],data.tokens)
        eq(z['tokens'],data.tokens)
        eq(m['names'],METRICS)
        eq(z['index'],np.arange(len(data)))
        eq(z['score'].argmax(1),z['selected'])
        sel=z['selected']
        y=z['y'][...,0]
        assert np.isin(y,[0,1]).all()
        y=y==1
        metric=m['metrics']
        assert abs(metric[np.arange(len(sel)),sel,6].mean(dtype=float)-.894606)<5e-7
        dac=metric[...,1]==1
        r=expit(z['z_safe'][...,0].astype(float))
        logs=np.array([v['log'] for v in read(Path(cfg['manifests'])/'val_manifest.json')['records']])
        result=confusion(y,dac,r,z['z_im'],sel,logs)
        print('val',result['all'],result['selected_bad'])
        atomic_json(OUT/'val.json',dict(source=info,counts=result))
        save(OUT/'val.npz',token=m['tokens'],log_name=logs,baseline_selected=sel,y=y,DAC=dac,R=r)
        controls,ego,poses=z['z_control'],z['ego'],z['poses']
    planner_type()
    from directe2e_heads.kinematic_bicycle import KinematicBicycle
    bike=KinematicBicycle()
    def part(idx):
        layer=bike(torch.from_numpy(controls[idx]),torch.from_numpy(ego[idx,0]))
        delta=abs(layer['traj_8'].numpy()-poses[idx])
        err=delta.max()
        matched=(delta[...,:2].max((2,3))<1e-4)&(delta[...,2].max(2)<1e-5)
        # CPU replay is approximate. Never replace the exported labels.
        assert np.isfinite(err) and err<.05,err
        steps,invalid=replay(data,idx,layer)
        return steps,invalid,err,layer['traj_20'].numpy(),matched
    groups=np.array_split(np.arange(len(data)),300)
    parts=[part(groups[0])]
    print('control probe',parts[0][2])
    with ThreadPoolExecutor(6) as pool:
        for j,p in enumerate(pool.map(part,groups[1:])):
            parts.append(p)
            if j%30==0:
                print(j+2)
    steps,invalid,errors,tr,matched=zip(*parts)
    steps=np.concatenate(steps)
    diff=(steps.min(2)>=0)!=y
    print('CPU y flips',diff.sum(),'max knot error',max(errors))
    print('matched',np.concatenate(matched).sum())
    save(WORK/'integration_tf32.npz',matched=np.concatenate(matched),traj20=np.concatenate(tr),steps=steps,invalid=np.concatenate(invalid),
         flip=diff,max_error=max(errors))


def v5():
    path=BASE/'navsim_v5c_scratch/epoch_7'
    info=read(path/'official.json')
    assert digest(path/'official.npz')==info['sha256']
    cfg5=read('configs/e2e/navsim_v5c_latent.json')
    train=Path(cfg5['work_dir'])/'train'
    data=PackedDataset(cfg5,'val')
    tokens=np.asarray(data.dataset.tokens)
    parts=merge_shards(train/'val/epoch_7',tokens)
    sel=parts['selected']
    with np.load(path/'official.npz') as m:
        eq(m['tokens'],tokens)
        eq(m['selected'],sel)
        eq(m['names'],METRICS)
        dac=m['metrics'][...,1]==1
    ckpt=train/'best.ckpt'
    assert digest(ckpt)==read(path.parent/'navtest/lock.json')['sha256']
    net=build(cfg5).eval()
    net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=False)['ema'],strict=True)
    ids=np.flatnonzero(~dac[np.arange(len(sel)),sel])
    results=[]
    start=time.monotonic()
    for t in range(0,len(ids),8):
        idx=ids[t:t+8]
        batch,_=torch.utils.data.default_collate([data[i] for i in idx])
        pred=net(**batch)
        layer=pred['layers'][-1]
        steps,invalid=replay(data.dataset,idx,layer)
        err=np.linalg.norm(pred['candidates'].numpy()[np.arange(len(idx)),sel[idx],:,:2]
                           -parts['poses'][idx,:,:2],axis=-1).max(1)
        assert np.isfinite(err).all()
        if t==0:
            print('target',len(ids),'probe',err,'projected seconds',(time.monotonic()-start)*len(ids)/len(idx))
            assert np.median(err)<.01
        results.append(dict(steps=steps,invalid=invalid,error=err,control=layer['z'].numpy(),
                            traj20=layer['traj_20'].numpy(),cpu_selected=pred['selected'].numpy()))
        if t%80==0:
            print(t,time.monotonic()-start)
    save(OUT/'v5_val_replay.npz',idx=ids,token=tokens[ids],baseline_selected=sel[ids],
         R=expit(parts['z_safe'][ids,:,0].astype(float)),DAC=dac[ids],poses=parts['poses'][ids],
         **{k:np.concatenate([v[k] for v in results]) for k in results[0]})


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.no_grad():
        if 'v5' in sys.argv:
            v5()
        else:
            with patch.object(torch,'einsum',interpolate):
                v4()
    assert not torch.cuda.is_initialized()
