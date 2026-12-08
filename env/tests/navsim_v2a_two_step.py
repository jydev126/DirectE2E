"""Two real cached samples / two updates before the full-cache DDP gate."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from env.navsim.data import NavtrainDataset
from env.navsim.train_v2a import losses,gradient_norms
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A


def main():
    p=argparse.ArgumentParser()
    for name in ('cache','index','out','config','nuimages'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--precision-check',action='store_true')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    world=int(os.getenv('WORLD_SIZE',1)); rank=int(os.getenv('RANK',0)); local=int(os.getenv('LOCAL_RANK',0))
    from env.navsim.device_guard import initialize_guard
    initialize_guard()
    torch.cuda.set_device(local)
    if world>1: dist.init_process_group('nccl')
    torch.manual_seed(0); cfg=json.loads(a.config.read_text())
    torch.backends.cuda.matmul.allow_tf32=cfg['tf32_matmul']; torch.backends.cudnn.allow_tf32=True
    # The first official log contains the first six index entries. Only use its committed rows.
    marker=a.cache/'logs/2021.05.12.19.36.12_veh-35_00005_00204.json'
    assert json.loads(marker.read_text())['count']==6
    data=NavtrainDataset(a.index,os.environ['OPENSCENE_DATA_ROOT'],'train')
    examples=[data[i] for i in range(2)]
    x={k:torch.stack([item[0][k] for item in examples]).cuda() for k in examples[0][0]}
    names=('semantics','det_boxes','det_valid_mask','future_boxes','future_valid','sdf','pseudo','pseudo_valid','has_valid_map','sample_weight')
    y={name:torch.from_numpy(np.array(np.load(a.cache/(name+'.npy'),mmap_mode='r')[:2])).cuda() for name in names}
    y['target']=torch.stack([item[1] for item in examples]).cuda()
    model=NavsimPlannerV2A(cfg['visual_config'],torch.from_numpy(np.load(a.cache/'navtrain_anchors_64_disp.npy')))
    model.load_nuimages(a.nuimages); model=model.cuda().train()
    net=DDP(model,device_ids=[local]) if world>1 else model
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    rows=[]
    for step in range(2):
        o=net(x,return_details=True); parts=losses(o,y,x)
        if world>1 and step==1:
            norms=gradient_norms(parts,o,model,world)
            if rank==0: print(json.dumps(dict(event="gradient_plumbing",raw_norms=norms.cpu().tolist())),flush=True)
        loss=parts['plan']+.5*parts['det']+parts['seg']
        loss.backward()
        missing=[name for name,p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing,missing
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),35,error_if_nonfinite=True)
        assert torch.isfinite(loss)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        row=dict(step=step+1,loss=float(loss),gradient_norm=float(norm),allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 **{k:float(v.detach()) for k,v in parts.items()})
        rows.append(row)
        if rank==0: print(json.dumps(row),flush=True)
    precision=None
    if a.precision_check:
        model.eval()
        with torch.inference_mode():
            torch.backends.cuda.matmul.allow_tf32=False; off=model(x,return_details=True)
            torch.backends.cuda.matmul.allow_tf32=True; on=model(x,return_details=True)
            values=[(off[k]-on[k]).abs().max() for k in ('poses','z_safe','z_im')]
            values.append((off['layers'][-1]['traj']-on['layers'][-1]['traj']).abs().max())
            differences=torch.stack(values)
            if world>1: dist.all_reduce(differences,op=dist.ReduceOp.MAX)
            assert torch.isfinite(differences).all()
        precision=dict(poses=float(differences[0]),safe=float(differences[1]),im=float(differences[2]),
                       all_proposals=float(differences[3]),enabled=bool(differences.max()<1e-3),weights_after_updates=2)
        if rank==0:
            (a.out/'tf32_trained.json').write_text(json.dumps(precision,indent=2)+'\n')
            print(json.dumps(dict(event='tf32_trained',**precision)),flush=True)
    if rank==0: (a.out/'two_step.json').write_text(json.dumps(dict(passed=True,world=world,calibration_applied=False,steps=rows),indent=2)+'\n')
    if world>1: dist.destroy_process_group()


if __name__=='__main__': main()
