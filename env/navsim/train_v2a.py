"""V2-A two-step/100-update gates and uninterrupted 8-epoch training."""
import argparse
import contextlib
import copy
import fcntl
import json
import math
import hashlib
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from env.navsim.train import update_ema,log
from env.navsim.visual_config import visual_identity
from env.navsim.v2a_data import NavtrainV2ADataset
from env.navsim.training_monitor import TrainingMonitor,TRAIN_PARTS,trajectory_distance
from env.runtime import digest
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.planner_head.navsim_losses import planning_losses
from mmdet3d.models.fbbev.planner_head.mmp_geometry import lane_direction_compliance
from mmdet3d.models.fbbev.aux_heads.navsim_aux_heads import NavsimAuxHeads


def move(item,device):
    return [{k:v.to(device,non_blocking=True) for k,v in group.items()} for group in item]


def losses(output,labels,features,model=None):
    result=planning_losses(output,labels['target'],labels,features['ego_status'])
    if 'aux' in output:
        result.update(NavsimAuxHeads.losses(output['aux'],labels))
    else:
        zero=result['plan']*0.0
        result.update(det=zero,seg=zero)
    # Weighted (loss_depth_weight) current-frame LiDAR depth BCE; zero when disabled.
    result['depth']=model.compute_depth_loss(labels['gt_depth'],output['depth']) if 'gt_depth' in labels else result['plan']*0.0
    return result


def gradient_norms(parts,output,model,world):
    tensors=[output['bev'],*[p for p in model.img_backbone.parameters() if p.requires_grad]]
    values=[]
    for name in ('det','seg','plan'):
        grads=torch.autograd.grad(parts[name],tensors,retain_graph=True,allow_unused=True)
        if any(g is None or not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'Invalid {name} calibration gradient')
        values.append(torch.stack((grads[0].square().sum(),sum(g.square().sum() for g in grads[1:]))))
    squared=torch.stack(values)
    if world>1: dist.all_reduce(squared)
    return (squared/world).sqrt()


def calibration_microbatch(parts,output,model,accumulation,state):
    """Accumulate the exact effective-batch gradient, retaining distinct BEV samples."""
    tensors=[output['bev'],*[p for p in model.img_backbone.parameters() if p.requires_grad]]
    bev=[]; backbone=[]
    for name in ('det','seg','plan'):
        grads=torch.autograd.grad(parts[name],tensors,retain_graph=True,allow_unused=True)
        if any(g is None or not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'Invalid effective-batch {name} gradient')
        bev.append(grads[0].square().sum()/accumulation**2)
        backbone.append(torch.cat([g.reshape(-1) for g in grads[1:]])/accumulation)
    value=(torch.stack(bev),torch.stack(backbone))
    if state is None: return value
    state[0].add_(value[0]); state[1].add_(value[1])
    return state


def calibration_norms(state,world):
    bev,backbone=state
    if world>1:
        dist.all_reduce(bev); dist.all_reduce(backbone)
    return torch.stack((bev.sqrt()/world,backbone.norm(dim=1)/world),-1)


def calibrate(norms,cfg):
    values=norms.cpu().numpy(); result={}
    for i,name in enumerate(('det','seg')):
        ratios=values[i]/values[2]
        lower=float(np.max(.5/ratios)); upper=float(np.min(2.5/ratios))
        if not np.isfinite([lower,upper]).all() or lower>upper:
            raise RuntimeError(f'One scalar cannot meet both BEV/backbone gradient bands: {name} {ratios}')
        weight=float(np.clip(1/np.sqrt(np.prod(ratios)),lower,upper))
        result['w_'+name]=weight
        result[name+'_ratios']=(ratios*weight).tolist()
    result['raw_norms_det_seg_plan_bev_backbone']=values.tolist()
    result['single_calibration']=True
    result['effective_batch']=32
    result['initial_weights']={name:cfg['w_'+name] for name in ('det','seg')}
    result['before_weighted_ratios']={name:(values[i]*cfg['w_'+name]/values[2]).tolist() for i,name in enumerate(('det','seg'))}
    result['weighted_norms_after']=np.stack((values[0]*result['w_det'],values[1]*result['w_seg'],values[2])).tolist()
    return result


@torch.no_grad()
def validate(model,loader,device,world,limit=0):
    model.eval(); has_aux=hasattr(model,'aux_heads'); total=torch.zeros(16,device=device,dtype=torch.float64)
    for i,item in enumerate(loader):
        x,y=move(item,device); o=model(x,return_details=True,probe=has_aux)
        err=(o['poses'][...,:2]-y['target'][...,:2]).norm(dim=-1)
        modes=(o['layers'][-1]['traj']-y['target'][:,None,:,:2]).norm(dim=-1).mean(-1).min(-1).values
        total[:4]+=torch.stack((err.mean(-1).sum(),err[:,-1].sum(),modes.sum(),err.new_tensor(len(err))))
        total[12]+=trajectory_distance(o['poses'][...,:2])
        total[13]+=trajectory_distance(y['target'][...,:2])
        if 'lane_dir' in y:
            valid=torch.ones(len(err),o['poses'].size(1),device=device,dtype=torch.bool)
            ddc_out=lane_direction_compliance(o['poses'][:,None,:,:2],valid,y['lane_dir'],y['has_valid_map'])
            dv=ddc_out['ddc_valid'][:,0]
            total[14]+=(ddc_out['ddc'][:,0]&dv).sum(); total[15]+=dv.sum()
        if has_aux:
            pred=o['aux']['seg'].sigmoid()>.5; packed=y['semantics'].long()
            for j,c in enumerate((3,0)):
                gt=((packed>>c)&1).bool(); valid=torch.ones(len(gt),device=device,dtype=torch.bool) if c==3 else y['has_valid_map'].bool()
                total[4+j*2]+=((pred[:,c]&gt)&valid[:,None,None]).sum()
                total[5+j*2]+=((pred[:,c]|gt)&valid[:,None,None]).sum()
            hm=o['aux']['det']['heatmap'][:,0].sigmoid()
            peaks=hm.eq(torch.nn.functional.max_pool2d(hm[:,None],3,1,1)[:,0])&(hm>.1)
            for b in range(len(err)):
                mask=y['det_valid_mask'][b]&(y['det_boxes'][b,:,9]==0)
                gt=y['det_boxes'][b,mask]
                scores,indices=(hm[b]*peaks[b]).flatten().topk(48)
                indices=indices[scores>.1]
                yx=torch.stack((indices//128,indices%128),-1)
                if len(gt) and len(yx):
                    off=o['aux']['det']['offset'][b,:,yx[:,0],yx[:,1]].T
                    xy=(yx.flip(-1)+off)*.5+gt.new_tensor([-16.,-32.])
                    distance=torch.cdist(gt[:,:2],xy); nearest=distance.argmin(-1); hit=distance.min(-1).values<=2
                    total[8]+=hit.sum()
                    vel=o['aux']['det']['vel'][b,:,yx[nearest,0],yx[nearest,1]].T
                    total[10]+=(vel[hit]-gt[hit,7:9]).norm(dim=-1).sum(); total[11]+=hit.sum()
                total[9]+=len(gt)
        if limit and i+1>=limit: break
    if world>1: dist.all_reduce(total)
    v=total.cpu().tolist()
    return dict(ade=v[0]/v[3],fde=v[1]/v[3],minade=v[2]/v[3],samples=int(v[3]),
                vehicle_iou=v[4]/max(v[5],1),drivable_iou=v[6]/max(v[7],1),
                vehicle_center_recall=v[8]/max(v[9],1),vehicle_speed_error=v[10]/max(v[11],1),
                progress_ratio=v[12]/max(v[13],1e-6),predicted_distance_m=v[12],gt_distance_m=v[13],
                ddc_rate=v[14]/max(v[15],1),ddc_valid_samples=int(v[15]),
                center_recall_threshold_m=2.,heatmap_threshold=.1,max_vehicle_detections=48)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','index','cache','out','nuimages'): p.add_argument('--'+name,type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--gate',choices=('two-step','benchmark')); mode.add_argument('--full',action='store_true')
    a=p.parse_args(); cfg=json.loads(a.config.read_text())
    if cfg['arch_version']!='v2a': raise ValueError('V2-A config required')
    if a.gate=='benchmark' and 'gradient_calibration' in cfg: raise ValueError('Auxiliary weights already locked; no second calibration')
    world=int(os.getenv('WORLD_SIZE',1)); rank=int(os.getenv('RANK',0)); local=int(os.getenv('LOCAL_RANK',0))
    if a.gate!='two-step' and world!=4: raise ValueError('Formal V2-A batch requires four ranks')
    if world==4 and os.getenv('CUDA_VISIBLE_DEVICES')!='4,5,6,7': raise ValueError('V2-A formal runs must explicitly select physical PPU 4,5,6,7')
    from env.navsim.device_guard import initialize_guard
    device_proof=initialize_guard()
    device=torch.device('cuda',local); torch.cuda.set_device(device)
    if world>1: dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32=cfg['tf32_matmul']; torch.backends.cudnn.allow_tf32=cfg['tf32_cudnn']
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    if rank==0:
        a.out.mkdir(parents=True,exist_ok=True)
        lock=(a.out/'run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (a.out/'metrics.jsonl').exists(): raise FileExistsError(a.out)
    if world>1: dist.barrier()
    device_record=dict(rank=rank,pid=os.getpid(),logical_device=local,physical_device=local+4,
                       uuid=str(torch.cuda.get_device_properties(device).uuid),**device_proof)
    (a.out/f'device_rank{rank}.json').write_text(json.dumps(device_record,indent=2)+'\n')
    monitor=TrainingMonitor(a.out,device,rank,world)
    use_aux=bool(cfg.get('use_aux_heads',True))
    per_dev=int(cfg.get('per_device_batch_size',2))
    global_bs=int(cfg.get('global_batch_size',32))
    accumulation=max(1,global_bs//(per_dev*world))
    if world==4 and per_dev*world*accumulation!=global_bs:
        raise ValueError(f'per_dev({per_dev})*world({world})*accum({accumulation}) != global_bs({global_bs})')
    use_depth=float(cfg['model']['depth_net'].get('loss_depth_weight',0.))>0.
    train,val=[NavtrainV2ADataset(a.index,os.environ['OPENSCENE_DATA_ROOT'],s,a.cache,include_aux=use_aux,
                                  load_depth=use_depth and s=='train') for s in ('train','val')]
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,seed=0)
    options=dict(batch_size=per_dev,num_workers=cfg['workers'],pin_memory=True,persistent_workers=True,prefetch_factor=2)
    loader=DataLoader(train,sampler=sampler,**options)
    val_loader=DataLoader(val,sampler=range(rank,len(val),world),**options)
    model=NavsimPlannerV2A(cfg['visual_config'],torch.from_numpy(np.load(a.cache/'navtrain_anchors_64_disp.npy')),
                           auxiliary=use_aux,scoring_mode=cfg.get('scoring_mode','expected_pdms'),
                           num_quality=int(cfg.get('num_quality',5)))
    initialization=model.load_nuimages(a.nuimages); initialization["sha256"]=digest(a.nuimages); model=model.to(device)
    net=DDP(model,device_ids=[local]) if world>1 else model
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')],lr=cfg['lr']),
            dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad],lr=cfg['backbone_lr'])]
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    resolved,sha=visual_identity(cfg['visual_config']); step=0; timings=[]; progress=[]; calibration=None; calibration_state=None
    identity=dict(git_commit=os.getenv('DIRECTE2E_TRAIN_COMMIT'),
                  index_sha256=digest(a.index),cache_identity_sha256=digest(a.cache/'identity.json'),
                  source_sha256={str(p):digest(p) for p in [Path('env/navsim/train_v2a.py'),Path('env/navsim/v2a_data.py'),
                  Path('mmdet3d/models/navsim_planner_v2a.py'),Path('mmdet3d/models/fbbev/planner_head/navsim_mmp_head.py'),
                  Path('mmdet3d/models/fbbev/planner_head/navsim_losses.py'),Path('mmdet3d/models/fbbev/aux_heads/navsim_aux_heads.py'),
                  Path('mmdet3d/models/fbbev/view_transformation/navsim_projection.py'),
                  Path('mmdet3d/models/fbbev/planner_head/mmp_geometry.py'),
                  Path('mmdet3d/models/fbbev/view_transformation/fb_mmp_projection.py'),
                  Path('env/navsim/data.py'),Path('env/navsim/visual_config.py'),Path('env/navsim/training_monitor.py'),
                  Path('env/navsim/device_guard.py'),Path('env/navsim/device_guard.c'),Path('env/navsim/launch_v2a.sh')]})
    limit=2 if a.gate=='two-step' else 100 if a.gate=='benchmark' else 21280
    updates_per_epoch=math.ceil(len(loader)/accumulation)
    if world==4 and updates_per_epoch!=2660: raise ValueError('Expected 2660 updates per epoch')
    if rank==0: log(a.out,event='start',config=cfg,initialization=initialization,world=world,limit=limit,
                    physical_device_mask=os.getenv('CUDA_VISIBLE_DEVICES'),device_proof=device_proof,visual_config_sha256=sha,
                    train=len(train),val=len(val),updates_per_epoch=updates_per_epoch,identity=identity,
                    loss_depth_weight=float(cfg['model']['depth_net'].get('loss_depth_weight',0.)))
    profiler=None
    if a.gate=='benchmark':
        profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                    schedule=torch.profiler.schedule(wait=10,warmup=1,active=3,repeat=1),
                    on_trace_ready=lambda value:value.export_chrome_trace(str(a.out/f'device_trace_rank{rank}.json')))
        profiler.start()
    for epoch in range(8):
        net.train(); sampler.set_epoch(epoch); torch.manual_seed(epoch*world+rank)
        torch.cuda.synchronize(); start=data_start=time.perf_counter(); data_time=0.; samples=0; update_progress=torch.zeros(2,device=device)
        update_losses=torch.zeros(1+len(TRAIN_PARTS),device=device)
        for i,item in enumerate(loader):
            data_time+=time.perf_counter()-data_start; x,y=move(item,device)
            sync=(i+1)%accumulation==0 or i+1==len(loader)
            with net.no_sync() if world>1 and not sync else contextlib.nullcontext():
                output=net(x,return_details=True); parts=losses(output,y,x,model)
                # One measurement over all four microbatches and all four ranks.
                if a.gate=='benchmark' and step==99 and use_aux:
                    calibration_state=calibration_microbatch(parts,output,model,accumulation,calibration_state)
                    if sync:
                        norms=calibration_norms(calibration_state,world); calibration=calibrate(norms,cfg)
                        calibration_state=None
                loss=parts['plan']+parts['depth']+(cfg.get('w_det',0.)*parts['det']+cfg.get('w_seg',0.)*parts['seg'] if use_aux else 0.)
                monitor.check_finite(loss,step+1,epoch+1)
                update_losses+=torch.stack([loss.detach(),*[parts[name].detach() for name in TRAIN_PARTS]])*len(y['target'])
                (loss*len(y['target'])).backward()
            samples+=len(y['target'])
            selected=output['poses'][...,:2].detach(); gt=y['target'][...,:2]
            update_progress[0]+=torch.diff(selected,dim=1,prepend=torch.zeros_like(selected[:,:1])).norm(dim=-1).sum()
            update_progress[1]+=torch.diff(gt,dim=1,prepend=torch.zeros_like(gt[:,:1])).norm(dim=-1).sum()
            if not sync: data_start=time.perf_counter(); continue
            for param in model.parameters():
                if param.requires_grad and param.grad is None: raise RuntimeError('Missing training gradient')
                if param.grad is not None: param.grad.div_(samples)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),35,error_if_nonfinite=False)
            monitor.check_finite(norm,step+1,epoch+1,phase='gradient')
            ratio=(step+1)/1000 if step<1000 else .001+.999*(1+math.cos(math.pi*(step-1000)/(21280-1000-1)))/2
            for group,lr in zip(optimizer.param_groups,(float(cfg['lr']),float(cfg['backbone_lr']))): group['lr']=ratio*lr
            optimizer.step(); optimizer.zero_grad(set_to_none=True); update_ema(ema,model,.999)
            pair=update_progress.clone(); update_progress.zero_()
            if world>1: dist.all_reduce(pair)
            if world>1: dist.all_reduce(update_losses)
            mean_losses=update_losses/(samples*world)
            monitor.check_finite(mean_losses,step+1,epoch+1,phase='reduced_loss')
            values=dict(zip(('loss_total',*TRAIN_PARTS),mean_losses.cpu().tolist()))
            update_losses.zero_()
            progress.append(pair.cpu().tolist()); progress=progress[-100:]
            if step>=10640 and len(progress)==100 and np.sum(progress,axis=0)[0]<.6*np.sum(progress,axis=0)[1]:
                monitor.stop('training_progress_below_0.60',step+1,epoch+1,
                             details={'window_updates':100,'progress_ratio':float(np.sum(progress,axis=0)[0]/np.sum(progress,axis=0)[1])})
            step+=1; samples=0; torch.cuda.synchronize(); finish=time.perf_counter()
            timing=torch.tensor([data_time,finish-start,torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20],device=device)
            if world>1: dist.all_reduce(timing,op=dist.ReduceOp.MAX)
            timings.append(timing.cpu().tolist())
            progress_ratio=float(pair[0]/pair[1].clamp_min(1e-6))
            rates=[group['lr'] for group in optimizer.param_groups]
            monitor.training(step,values,float(norm),progress_ratio,rates)
            if rank==0 and (a.gate or step<=100 or step%20==0):
                log(a.out,event='update',step=step,epoch=epoch+1,loss=values['loss_total'],grad_norm=float(norm),
                    grad_norm_pre_clip=float(norm),lr_head=rates[0],lr_backbone=rates[1],is_finite=True,
                    data_time=timings[-1][0],iter_time=timings[-1][1],allocated_mib=timings[-1][2],reserved_mib=timings[-1][3],
                    progress_ratio=progress_ratio,predicted_distance_m=float(pair[0]),gt_distance_m=float(pair[1]),**values)
            if profiler is not None: profiler.step()
            del output,parts,loss; start=finish; data_start=time.perf_counter(); data_time=0.
            if step>=limit: break
        if a.gate:
            if profiler is not None: profiler.stop()
            val_summary=None; val_seconds=0.
            if a.gate=='benchmark':
                if world>1:
                    for buffer in ema.buffers(): dist.broadcast(buffer,0)
                torch.cuda.synchronize(); val_start=time.perf_counter()
                val_summary=validate(ema,val_loader,device,world,limit=20)
                torch.cuda.synchronize()
                duration=torch.tensor(time.perf_counter()-val_start,device=device)
                if world>1: dist.all_reduce(duration,op=dist.ReduceOp.MAX)
                val_seconds=float(duration)
            if rank==0:
                included=list(range(16,99)) if a.gate=='benchmark' else list(range(len(timings)))
                steady=np.asarray([timings[i] for i in included])
                result=dict(updates=step,data_time=float(steady[:,0].mean()),iter_time=float(steady[:,1].mean()),
                            allocated_mib=float(steady[:,2].max()),reserved_mib=float(steady[:,3].max()),
                            training_hours_21280=float(steady[:,1].mean()*21280/3600),calibration=calibration,
                            timing_updates=[i+1 for i in included],
                            timing_exclusions='warmup/profiling/export updates 1-16, gradient calibration update 100; steady updates 17-99',
                            device_activity_method='union of CUDA kernel durations / profiler step wall time; not SM occupancy')
                result['validation_measured']=val_summary
                result['validation_seconds']=val_seconds
                result['validation_hours_estimate']=val_seconds/max(1,val_summary['samples'] if val_summary else 1)*18179*8/3600
                checkpoint_start=time.perf_counter()
                torch.save(dict(config=cfg,resolved_visual_config=resolved,visual_config_sha256=sha,
                                model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                                step=step,epoch=0,partial_epoch=True,identity=identity,calibration=calibration),a.out/'gate_checkpoint.pth')
                result['checkpoint_seconds']=time.perf_counter()-checkpoint_start
                result['total_hours_estimate']=result['training_hours_21280']+result['validation_hours_estimate']+8*result['checkpoint_seconds']/3600
                (a.out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
                log(a.out,event='gate_complete',**result)
            break
        if world>1:
            for buffer in ema.buffers(): dist.broadcast(buffer,0)
        metrics=validate(ema,val_loader,device,world)
        if metrics['samples']!=18179: raise RuntimeError('Incomplete validation')
        monitor.validation(metrics,step,epoch+1)
        if rank==0:
            target=a.out/f'epoch_{epoch+1}.pth'; tmp=target.with_suffix('.tmp')
            torch.save(dict(config=cfg,resolved_visual_config=resolved,visual_config_sha256=sha,
                            model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                            epoch=epoch+1,step=step,ema_updates=step,initialization=initialization,val=metrics,identity=identity),tmp)
            tmp.replace(target); log(a.out,event='epoch',epoch=epoch+1,step=step,**metrics)
        if world>1: dist.barrier()
    monitor.close()
    if rank==0 and a.full:
        (a.out/'completed.json').write_text(json.dumps(dict(status='completed',step=step,epochs=8,ema_updates=step,
                                                         git_commit=identity['git_commit'],timestamp_unix=time.time()),indent=2)+'\n')
    if world>1: dist.destroy_process_group()


if __name__=='__main__': main()
