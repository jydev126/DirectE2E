"""Four-rank gate and fresh fits for V4.1/V5.1."""
import copy,json,math,os,sys,time
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from .recipes import config,config_path,GT
from .runtime import build,setup,Inputs,move,objective,optimizer
from .data import collate
from .io import ROOT,read,save,sha

def binding(k):
    files=[config_path(k),ROOT/'release.json']
    files.extend(Path(__file__).parent/f'{p}.py' for p in ('runtime','train','losses','data','geometry','recipes'))
    return {str(f.name):sha(f) for f in files}

def main(k,stage):
    cfg=config(k)
    assert stage in ('gate','train') and sha(ROOT/'release.json')==GT
    gate=stage=='gate'
    out=Path(cfg['work_dir'])/stage
    out.mkdir(exist_ok=True,parents=True)
    prov=binding(k)
    if not gate:
        g=read(out.parent/'gate/summary.json')
        assert g['updates']==100 and g['passed'] and g['binding']==prov
    rank=int(os.environ['LOCAL_RANK'])
    device,uuid=setup(k,rank)
    dist.init_process_group('nccl',timeout=timedelta(hours=2),device_id=device)
    assert dist.get_world_size()==4 and dist.get_rank()==rank
    save(out/f'device_rank{rank}.json',dict(uuid=uuid,rank=rank,port=os.environ['MASTER_PORT'],pid=os.getpid(),binding=prov))
    if rank==0:
        print('init',k,stage,os.environ['EXPECTED_UUIDS'],os.environ['MASTER_PORT'],GT)
        save(out/'config.json',cfg)
    net=build(k,cfg).to(device)
    ddp=torch.nn.parallel.DistributedDataParallel(net,device_ids=[rank],static_graph=k in 'ln')
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=optimizer(net,cfg,k)
    rates=[g['lr'] for g in opt.param_groups]
    acc=cfg['accumulation']
    batch=cfg['per_device_batch_size']
    assert acc*batch*4==32
    steps=100 if gate else 2660
    if k=='t':
        from .temporal import dataset
        ds=dataset('train',gate)
    else:
        ds=Inputs(k,cfg,'train')
    assert len(ds)==(3200 if k=='t' and gate else 85109)
    ids=list(range(steps*8))
    loader=DataLoader(ds,sampler=ids,batch_size=batch,num_workers=cfg['workers'],prefetch_factor=2,
        persistent_workers=True,pin_memory=True,collate_fn=ds.batch if k=='t' else collate,
        generator=torch.Generator().manual_seed(0))
    assert len(loader)==steps*acc
    if rank==0: print('ready',k,len(ds),len(loader),batch,acc)
    curve=[]
    start_epoch=1
    if not gate:
        from .validation import resume,finish_epoch
        start_epoch,curve=resume(out,net,ema,opt,cfg,prov)
    dist.barrier()
    for epoch in range(start_epoch,2 if gate else cfg['epochs']+1):
        seed=epoch if k in 'ln' else epoch-1
        order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed)).tolist()
        if gate and k=='t':
            order=list(range(len(ds)))
        ids[:]=(order+order[:11])[rank:steps*32:4]
        torch.manual_seed(4*(epoch-1)+rank)
        ddp.train()
        it=iter(loader)
        rows=[]
        t=time.monotonic()
        for i in range(steps):
            step=(epoch-1)*2660+i
            warm=cfg['warmup_steps']
            low=cfg['minimum_lr_ratio']
            scale=(step+1)/warm if step<warm else low+(1-low)*(1+math.cos(math.pi*(step-warm)/(2660*cfg['epochs']-warm-1)))/2
            for group,base in zip(opt.param_groups,rates):
                group['lr']=base*scale
            opt.zero_grad(set_to_none=True)
            sums=0
            slots=0
            for micro in range(acc):
                if k=='t':
                    from env.e2e.v5dt.data import move_inputs
                    x,y,_=next(it)
                    x=move_inputs(x,device)
                else:
                    x,y=next(it)
                    assert y['index'].tolist()==ids[(i*acc+micro)*batch:(i*acc+micro+1)*batch]
                    x=move(x,device)
                slots=max(slots,y['future_boxes'].shape[1])
                y=move(y,device)
                total,raw,pred=objective(k,ddp,x,y,cfg)
                assert torch.isfinite(total) and torch.equal(pred['selected'],pred['score'].argmax(-1))
                keys=list(raw)
                sums=sums+torch.stack([total.detach(),*[v.detach() for v in raw.values()]])/acc
                (total/acc).backward()
                del pred,raw,total,x,y
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
            if not norm>0: raise FloatingPointError('Zero gradient')
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-cfg['ema_decay'])
                for a,b in zip(ema.buffers(),net.buffers()): a.copy_(b)
            dist.all_reduce(sums)
            sums/=4
            health=torch.tensor([torch.cuda.max_memory_allocated()/2**30,slots,float(norm)],device=device)
            dist.all_reduce(health,op=dist.ReduceOp.MAX)
            assert torch.isfinite(sums).all()
            if rank==0:
                now=time.monotonic()
                row=dict(epoch=epoch,step=step+1,unix=time.time(),seconds=now-t,lr=cfg['lr']*scale,
                         peak_gib=float(health[0]),boxes=int(health[1]),grad=float(health[2]),
                         **dict(zip(['total']+keys,sums.tolist())))
                rows.append(row)
                with (out/'iterations.jsonl').open('a') as f: print(json.dumps(row,allow_nan=False),file=f)
                if i<3 or (i+1)%20==0: print(row)
                t=now
        if gate:
            if rank==0:
                first,last=[sum(v['total'] for v in part)/20 for part in (rows[:20],rows[-20:])]
                info=dict(updates=len(rows),first=first,last=last,peak=rows[-1]['peak_gib'],binding=prov,
                          passed=last<first and len(rows)==100 and rows[-1]['peak_gib']<31)
                save(out/'summary.json',info)
                print('gate',info)
                assert info['passed']
        elif finish_epoch(k,cfg,out,epoch,net,ema,opt,curve,prov,device):
            break
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    main(*sys.argv[1:])
