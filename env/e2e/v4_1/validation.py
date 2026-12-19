"""EMA validation on four ranks with a durable epoch boundary."""
import os,subprocess
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader,default_collate
from .io import save,read,sha
from .runtime import Inputs,move,forward

def stopped(curve):
    return len(curve)>=3 and curve[-3]['pdms']>curve[-2]['pdms']>curve[-1]['pdms']

def link(path,target):
    tmp=path.with_suffix('.linking')
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(path)

def resume(out,net,ema,opt,cfg,prov):
    if not (out/'last.json').exists():
        return 1,[]
    mark=read(out/'last.json')
    path=out/mark['file']
    assert sha(path)==mark['checkpoint_sha256']
    s=torch.load(path,map_location='cpu',weights_only=False)
    assert s['config']==cfg and s['binding']==prov and s['epoch']==mark['epoch']
    for key,obj in [('model',net),('ema',ema),('optimizer',opt)]:
        obj.load_state_dict(s[key])
    return (cfg['epochs']+1 if mark['done'] else s['epoch']+1),mark['curve']

class Images(Inputs):
    def __getitem__(self,i):
        if self.k in 'cd':
            x,(idx,t)=super().__getitem__(i)
            return x,idx,t
        if self.k=='n':
            return super().__getitem__(i)
        if self.k=='l':
            from env.e2e.v4l_val import ValImagesV4L
            return ValImagesV4L.__getitem__(self,i)
        token,h,target=self.record(i)
        assert token==self.tokens[i]
        if self.k=='a':
            from env.e2e.v4a_data import mixed_features,data
            a=data.AgentInput.from_scene_dict_list(h,self.blobs,data.HISTORY,data.sensor_config())
            x,_=mixed_features(a,self.hw)
        else:
            x,target=self.sample(token,h,target)
        return x,i,target

def validation_data(k,cfg):
    if k=='t':
        from .temporal import dataset
        return dataset('val',False)
    return Images(k,cfg,'val')

def batches(ds,k,cfg,device,rank):
    ids=range(rank,len(ds),4)
    loader=DataLoader(ds,sampler=ids,batch_size=cfg['per_device_batch_size'],num_workers=cfg['val_workers'],
                      prefetch_factor=1,collate_fn=ds.batch if k=='t' else default_collate)
    for x,i,y in loader:
        if k=='t':
            from env.e2e.v5dt.data import move_inputs
            x=move_inputs(x,device)
        else:
            x=move(x,device)
        yield x,i,y

def selected(pred):
    sel=pred['selected']
    cand=pred['layers'][-1]['traj_8']
    assert torch.equal(sel,pred['score'].argmax(-1)) and torch.isfinite(cand).all()
    return sel,cand[torch.arange(len(sel),device=sel.device),sel].float()

@torch.no_grad()
def validate(k,cfg,ema,path,device):
    rank=dist.get_rank()
    path.mkdir(parents=True,exist_ok=True)
    ds=validation_data(k,cfg)
    assert len(ds)==18179
    parts=[]
    for x,i,y in batches(ds,k,cfg,device,rank):
        sel,tr=selected(forward(k,ema,x))
        poses=tr.cpu()
        ade=(poses[...,:2]-y[...,:2]).norm(dim=-1).mean(-1)
        parts.append((i,sel.cpu(),poses,ade))
    ids,sel,poses,ade=[torch.cat(col).numpy() for col in zip(*parts)]
    np.testing.assert_array_equal(ids,np.arange(rank,len(ds),4))
    np.savez(path/f'rank_{rank}.npz',index=ids,selected=sel,poses=poses,ade=ade,tokens=np.asarray(ds.tokens)[ids])
    dist.barrier()
    if rank==0:
        env={k:v for k,v in os.environ.items() if k not in ('MASTER_PORT','MASTER_ADDR','RANK','LOCAL_RANK','WORLD_SIZE')}
        code='from env.e2e.v4a_val import score; from pathlib import Path; import sys; print(score(Path(sys.argv[1])))'
        subprocess.run(['bash','env/e2e/v4_1/run.sh','cpu','-c',code,str(path)],env=env,check=True,timeout=5400)

def finish_epoch(k,cfg,out,epoch,net,ema,opt,curve,prov,device):
    rank=dist.get_rank()
    for buf in ema.buffers():
        if buf.numel():
            dist.broadcast(buf,0)
    suffix='.ckpt' if k in 'acdt' else '.pth'
    ck=out/f'epoch_{epoch}{suffix}'
    if rank==0:
        tmp=ck.with_suffix('.writing')
        torch.save(dict(epoch=epoch,step=2660*epoch,model=net.state_dict(),ema=ema.state_dict(),
                        optimizer=opt.state_dict(),config=cfg,binding=prov),tmp)
        tmp.replace(ck)
        digest=sha(ck)
    dist.barrier()
    if epoch>=5:
        path=Path(cfg['eval_dir'])/f'epoch_{epoch}'
        validate(k,cfg,ema,path,device)
        if rank==0:
            stats=read(path/'metrics.json')
            assert stats['slices']['all']['n']==18179 and 0<=stats['val_score']<=1
            save(path/'metrics.json',dict(stats,checkpoint_sha256=digest))
            curve.append(dict(epoch=epoch,step=epoch*2660,pdms=stats['val_score'],checkpoint_sha256=digest))
            assert [v['epoch'] for v in curve]==list(range(5,epoch+1))
            best=max(curve,key=lambda v:v['pdms'])
            link(out/('best'+suffix),f"epoch_{best['epoch']}{suffix}")
            save(out/'best.json',best)
            if k in 'cdt':
                (out/'val').mkdir(exist_ok=True)
                link(out/'val'/path.name,path.resolve())
    flag=torch.zeros(1,device=device,dtype=torch.int32)
    if rank==0:
        done=epoch==cfg['epochs'] or stopped(curve)
        save(out/'curve.json',curve)
        link(out/('last'+suffix),ck.name)
        save(out/'last.json',dict(epoch=epoch,checkpoint_sha256=digest,file=ck.name,curve=curve,done=done))
        print('epoch complete',epoch,curve,done)
        flag.fill_(int(done))
    dist.broadcast(flag,0)
    return bool(flag.item())
