"""Frozen official DrivoR visual scorer applied to unchanged DirectE2E candidates."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HEADS=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
       'ego_progress','comfort','driving_direction_compliance']
OFFICIAL_SHA='0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d'


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_model(source,packages,checkpoint,device):
    sys.path.insert(0,str(packages.resolve()))
    import timm
    import torch
    import navsim.agents
    from omegaconf import OmegaConf
    navsim.agents.__path__.append(str((source/'navsim/agents').resolve()))
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
    config=OmegaConf.load(source/'navsim/planning/script/config/common/agent/drivoR.yaml')['config']
    if digest(checkpoint)!=OFFICIAL_SHA:raise ValueError('Official train-only checkpoint digest mismatch')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    raw=ck.get('state_dict',ck)
    state={}
    for k,v in raw.items():
        for prefix in ['agent._drivor_model.','_drivor_model.']:
            if k.startswith(prefix):k=k[len(prefix):];break
        state[k]=v
    factory=timm.create_model
    def offline_factory(name,*a,**kw):
        # The complete encoder is in the strictly loaded checkpoint. Avoid an
        # unrelated second pretrained download and do not change architecture.
        kw['pretrained']=False;kw.pop('pretrained_cfg_overlay',None)
        return factory(name.removeprefix('timm/'),*a,**kw)
    timm.create_model=offline_factory
    try:model=DrivoRModel(config)
    finally:timm.create_model=factory
    model.load_state_dict(state,strict=True)
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint')
    identity=dict(checkpoint_sha256=OFFICIAL_SHA,state_entries=len(state),timm=timm.__version__,
                  config=OmegaConf.to_container(config,resolve=True),torch=torch.__version__,
                  source=str(source),source_files={str(p.relative_to(source)):digest(p) for p in (source/'navsim/agents/drivoR').rglob('*.py')},
                  initialization='native timm architecture pretrained=False; full official checkpoint strict=True')
    return model.to(device).eval(),DrivoRFeatureBuilder(config),config,identity


def scene_features(model,features):
    return model.image_backbone(features['image'],model.scene_embeds.repeat(len(features['image']),1,1,1))


def external_logits(model,features,scene,poses):
    ego=model.hist_encoding(features['ego_status'][:,-1])[:,None]
    emb=model.pos_embed(poses.reshape(len(poses),poses.shape[1],-1))
    tokens=model.scorer_attention(emb,scene)+ego
    logits=model.scorer(poses,tokens)[0]
    import torch
    return torch.stack([logits[k] for k in HEADS],-1)


def native_score(logits):
    q=logits.sigmoid()
    return q[...,0].log()+q[...,1].log()+(5*q[...,2]+5*q[...,3]+2*q[...,4]).log()


class Inputs:
    def __init__(self,loader,builder,tokens,poses,ids):
        self.loader,self.builder,self.tokens,self.poses,self.ids=loader,builder,tokens,poses,ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,j):
        import torch
        i=self.ids[j];token=str(self.tokens[i])
        f=self.builder.compute_features(self.loader.get_agent_input_from_token(token))
        return i,f,torch.from_numpy(np.array(self.poses[i],copy=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','packages','checkpoint','table','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--preflight',action='store_true')
    args=p.parse_args();t0=time.perf_counter()
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from env.navsim.device_guard import initialize_guard
    proof=initialize_guard();rank=int(os.getenv('RANK','0'));world=int(os.getenv('WORLD_SIZE','1'));local=int(os.getenv('LOCAL_RANK','0'))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Avoid CPU fused MHA vs accelerator fastpath changes in the numerical gate.
    torch.backends.mha.set_fastpath_enabled(False)
    model,builder,config,identity=load_model(args.source,args.packages,args.checkpoint,device)
    import yaml
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter,SensorConfig
    table=np.load(args.table);tokens=table['tokens'];poses=table['poses64']
    total=min(args.limit,len(tokens)) if args.limit else len(tokens)
    tokens=tokens[:total];poses=poses[:total];ids=list(range(rank,total,world))
    spec_path=Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec={k:v for k,v in yaml.safe_load(spec_path.read_text()).items() if not k.startswith('_')}
    spec['tokens']=tokens.tolist()
    sensor=SensorConfig(**{k:list(config[k]) for k in ['cam_f0','cam_b0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','lidar_pc']})
    loader=SceneLoader(Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/test',
                       Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test',SceneFilter(**spec),sensor)
    assert set(loader.tokens)==set(tokens)
    data=DataLoader(Inputs(loader,builder,tokens,poses,ids),batch_size=args.batch_size,num_workers=args.workers,
                    pin_memory=True,**({'prefetch_factor':2} if args.workers else {}))
    args.out.mkdir(parents=True,exist_ok=True);saved=[];gate={};done=0
    with torch.inference_mode():
        for indices,features,candidates in data:
            f={k:v.to(device) for k,v in features.items()};cand=candidates.to(device)
            scene=scene_features(model,f);logits=external_logits(model,f,scene,cand)
            score=native_score(logits)
            if not torch.isfinite(logits).all() or not torch.isfinite(score).all():raise ValueError('Nonfinite DrivoR scorer')
            if args.preflight and done==0:
                orig=model(f)
                rep=external_logits(model,f,scene,orig['proposals'])
                ref=torch.stack([orig['pred_logit'][k] for k in HEADS],-1)
                gate['native_logits_max_error']=float((rep-ref).abs().max())
                gate['native_score_max_error']=float((native_score(rep)-orig['pdm_score']).abs().max())
                perm=torch.arange(63,-1,-1,device=device)
                permuted=external_logits(model,f,scene,cand[:,perm])[:,perm]
                gate['permutation_logits_max_error']=float((permuted-logits).abs().max())
                # CPU reference checks the entire frozen scorer using identical
                # observed scene tokens; this is not a CPU vision-encoder audit.
                cpu=copy.copy(model)
                cpu._modules={**model._modules}
                for key in ['hist_encoding','pos_embed','scorer_attention','scorer']:
                    setattr(cpu,key,copy.deepcopy(getattr(model,key)).cpu())
                cpulogits=external_logits(cpu,{k:v.cpu() for k,v in f.items()},scene.cpu(),cand.cpu())
                gate['cpu_scorer_logits_max_error']=float((cpulogits-logits.cpu()).abs().max())
                gate['input_poses_max_error']=float((cand.cpu()-candidates).abs().max())
                if max(gate.values())>2e-4:raise ValueError(f'DrivoR numerical gate failed: {gate}')
                del cpu,orig
            idx=score.argmax(-1)
            saved.append(dict(idx=indices.numpy(),z=logits.cpu().numpy(),selected=idx.cpu().numpy(),score=score.cpu().numpy()))
            done+=len(indices)
            if done%100<len(indices) or done==len(ids):
                print(f'[DrivoR rank{rank}] {done}/{len(ids)} seconds={time.perf_counter()-t0:.1f}',flush=True)
    np.savez(args.out/f'rank{rank}.npz',**{k:np.concatenate([x[k] for x in saved]) for k in saved[0]})
    (args.out/f'device_rank{rank}.json').write_text(json.dumps(dict(proof=proof,gate=gate),indent=2)+'\n')
    if world>1:dist.barrier()
    if rank==0:
        parts=[np.load(args.out/f'rank{i}.npz') for i in range(world)]
        ids=np.concatenate([x['idx'] for x in parts]);order=np.argsort(ids)
        assert np.array_equal(ids[order],np.arange(total))
        merged={k:np.concatenate([x[k] for x in parts])[order] for k in ['z','selected','score']}
        np.savez(args.out/'rerank.npz',tokens=tokens,**merged)
        from env.e2e.navsim_scorer_experiments import metrics_summary
        summary=dict(samples=total,identity=identity,seconds=time.perf_counter()-t0,source_sha256=digest(__file__),
                     candidate_table_sha256=digest(args.table),candidate_poses_sha256=hashlib.sha256(poses.tobytes()).hexdigest(),
                     metrics=metrics_summary(table['metrics'][:total],merged['selected']),
                     baseline=metrics_summary(table['metrics'][:total],table['selected'][:total]),
                     changed=int((merged['selected']!=table['selected'][:total]).sum()),
                     preflight_only=args.preflight,selection='official DrivoR NAVSIM-v1: NC*DAC*(5*TTC+5*EP+2*Comfort); DDC weight 0',
                     input='official current-frame front/back/left-front/right-front at 1148x672; original ego input; unchanged external 64x8x3 candidates')
        (args.out/'verified.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in summary.items() if k!='identity'}),flush=True)
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
