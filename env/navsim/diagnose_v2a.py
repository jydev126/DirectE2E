"""Final EMA paired visual dependence diagnostics and independent frozen BEV probe."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sqlite3
import zlib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from env.navsim.v2a_data import NavtrainV2ADataset
from env.navsim.visual_config import validate_visual_checkpoint
from env.navsim.train_v2a import move,validate
from env.runtime import digest
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.planner_head.navsim_losses import geometry


def selected_tokens(index,dataset):
    groups={}
    with sqlite3.connect(index.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        for i,rowid in enumerate(dataset.ids):
            blob=db.execute('SELECT data FROM scenes WHERE rowid=?',(rowid,)).fetchone()[0]
            history,_=pickle.loads(zlib.decompress(blob))
            log=history[-1]['cams']['CAM_F0']['data_path'].split('/')[0]
            groups.setdefault(log,[]).append(i)
    rng=np.random.default_rng(0)
    logs=sorted(groups); queues={name:list(rng.permutation(groups[name])) for name in logs}
    chosen=[]
    while len(chosen)<1000:
        for name in logs:
            if queues[name]: chosen.append((int(queues[name].pop()),name))
            if len(chosen)==1000: break
    # Choose a deterministic permutation with no source from the same log.
    ordered=sorted(chosen,key=lambda pair:(pair[1],pair[0]))
    donors=ordered[500:]+ordered[:500]
    assert all(a[1]!=b[1] for a,b in zip(ordered,donors))
    return [dict(index=i,log=name,token=dataset.tokens[i],donor_index=j,donor_token=dataset.tokens[j],donor_log=other)
            for (i,name),(j,other) in zip(ordered,donors)]


@torch.no_grad()
def paired(model,dataset,records,out,device):
    rows=[]
    for number,record in enumerate(records):
        x,y=dataset[record['index']]; donor,_=dataset[record['donor_index']]
        x={k:v[None].to(device) for k,v in x.items()}; y={k:v[None].to(device) for k,v in y.items()}
        bev=model.encode_bev(x)
        for mode in ('normal','image_shuffle','ego_blind','bev_blind'):
            status=x['ego_status']; feature=bev
            if mode=='image_shuffle':
                shuffled=dict(x,images=donor['images'][None].to(device)); feature=model.encode_bev(shuffled)
            elif mode=='ego_blind': status=torch.zeros_like(status)
            elif mode=='bev_blind': feature=torch.zeros_like(feature)
            pred=model.planner_head(feature,status,x['command']); path=pred['poses'][...,:2]
            if not torch.isfinite(pred['poses']).all(): raise FloatingPointError('Nonfinite paired diagnostic')
            error=(path-y['target'][...,:2]).norm(dim=-1)
            safety=geometry(path[:,None],y,pred['poses'][:,None,:,2])
            length=torch.diff(path,dim=1,prepend=torch.zeros_like(path[:,:1])).norm(dim=-1).sum()
            gt=y['target'][...,:2]; gt_length=torch.diff(gt,dim=1,prepend=torch.zeros_like(gt[:,:1])).norm(dim=-1).sum()
            rows.append(dict(token=record['token'],mode=mode,ade=float(error.mean()),fde=float(error[0,-1]),
                             collision=not bool(safety['nc'][0,0]),progress_m=float(length),gt_progress_m=float(gt_length),
                             poses=pred['poses'][0].cpu().tolist()))
        if (number+1)%50==0: print(json.dumps(dict(event='paired',samples=number+1)),flush=True)
    summary={}
    for mode in ('normal','image_shuffle','ego_blind','bev_blind'):
        values=[row for row in rows if row['mode']==mode]
        summary[mode]={key:float(np.mean([v[key] for v in values])) for key in ('ade','fde','collision','progress_m','gt_progress_m')}
        summary[mode]['progress_ratio']=sum(v['progress_m'] for v in values)/max(sum(v['gt_progress_m'] for v in values),1e-6)
    (out/'paired.json').write_text(json.dumps(dict(samples=1000,summary=summary,rows=rows),indent=2)+'\n')
    return summary


def frozen_probe(model,train,val,out,device):
    """Prior probe protocol: 514 trainable parameters, Adam 1e-3, BCE, 2 full epochs, batch 8."""
    model.eval().requires_grad_(False)
    versions={name:value._version for name,value in model.state_dict(keep_vars=True).items()}
    torch.manual_seed(0); probe=torch.nn.Conv2d(256,2,1).to(device)
    optimizer=torch.optim.Adam(probe.parameters(),lr=1e-3)
    loaders={split:DataLoader(data,batch_size=8,shuffle=False,num_workers=6,pin_memory=True,persistent_workers=True,prefetch_factor=2)
             for split,data in [('train',train),('val',val)]}
    for epoch in range(2):
        seen=0
        for step,item in enumerate(loaders['train']):
            x,y=move(item,device)
            with torch.no_grad(): feature=model.encode_bev(x)
            packed=y['semantics'].long(); target=torch.stack((((packed>>3)&1),(packed&1)),1).float()
            valid=torch.stack((torch.ones_like(y['has_valid_map']),y['has_valid_map']),1).to(feature)
            loss=(F.binary_cross_entropy_with_logits(probe(feature),target,reduction='none')*valid[:,:,None,None]).sum()/(valid.sum()*128*128).clamp_min(1)
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); seen+=len(target)
            assert all(p.grad is None for p in model.parameters())
            if step%100==0: print(json.dumps(dict(event='probe_train',epoch=epoch+1,step=step,loss=float(loss))),flush=True)
        assert seen==85109
    intersection=torch.zeros(2,device=device,dtype=torch.float64); union=intersection.clone(); seen=0
    with torch.no_grad():
        for item in loaders['val']:
            x,y=move(item,device); predicted=probe(model.encode_bev(x))>0; packed=y['semantics'].long()
            target=torch.stack((((packed>>3)&1),(packed&1)),1).bool()
            valid=torch.stack((torch.ones_like(y['has_valid_map']),y['has_valid_map']),1).bool()[:,:,None,None]
            intersection+=((predicted&target)&valid).sum((0,2,3)); union+=((predicted|target)&valid).sum((0,2,3)); seen+=len(target)
    assert seen==18179 and versions=={name:value._version for name,value in model.state_dict(keep_vars=True).items()}
    result=dict(vehicle_iou=float(intersection[0]/union[0].clamp_min(1)),drivable_iou=float(intersection[1]/union[1].clamp_min(1)),
                train_epochs=2,train_samples_per_epoch=85109,val_samples=seen,trainable_parameters=514,model_frozen=True,
                previous_nuscenes_vehicle_iou=.001019,comparison_limit='Different datasets and label rasterization; same linear probe optimizer/epochs, not a controlled causal comparison')
    torch.save(dict(state_dict=probe.state_dict(),meta=result),out/'linear_probe.pth')
    (out/'linear_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','index','cache','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--probe',action='store_true',help='Run independent full-train frozen linear probe after paired diagnostics')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); device=torch.device('cuda')
    from env.navsim.device_guard import initialize_guard
    initialize_guard()
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=True); validate_visual_checkpoint(cp)
    if cp['config']['arch_version']!='v2a' or cp['step']!=21280 or cp['ema_updates']!=21280: raise ValueError('Expected final uninterrupted V2-A EMA')
    torch.backends.cuda.matmul.allow_tf32=cp['config']['tf32_matmul']; torch.backends.cudnn.allow_tf32=cp['config']['tf32_cudnn']
    model=NavsimPlannerV2A(cp['config']['visual_config'],cp['ema']['planner_head.anchors_64_disp'])
    model.load_state_dict(cp['ema'],strict=True); model=model.to(device).eval().requires_grad_(False)
    train,val=[NavtrainV2ADataset(a.index,os.environ['OPENSCENE_DATA_ROOT'],s,a.cache) for s in ('train','val')]
    records=selected_tokens(a.index,val)
    token_file=a.out/'tokens_1000.json'; payload=json.dumps(records,indent=2)+'\n'
    if token_file.exists() and token_file.read_text()!=payload: raise ValueError('Diagnostic token manifest changed')
    token_file.write_text(payload)
    summary=dict(checkpoint_sha256=digest(a.checkpoint),tokens_sha256=digest(token_file),paired=paired(model,val,records,a.out,device))
    loader=DataLoader(Subset(val,[r['index'] for r in records]),batch_size=2,num_workers=6,prefetch_factor=2)
    summary['auxiliary']=validate(model,loader,device,1)
    if a.probe: summary['probe']=frozen_probe(model,train,val,a.out,device)
    (a.out/'verified.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__': main()
