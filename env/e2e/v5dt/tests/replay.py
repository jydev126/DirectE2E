"""Additional CPU check of full state replay, fixed-pool scoring and epoch recovery."""
import torch
import numpy as np
from pathlib import Path
from env.e2e.v5dt.evaluate import single_lock, inference, base, config, build
from env.e2e.v5dt.analysis import all64, auc
from env.e2e.v5dt.units import activate, sample
from env.e2e.v5dt.common import keep_history, sha
from env.e2e.v5c_train import make_optimizer, resume_epoch
from env.e2e.v5b_val import val_records,save_checkpoint
from env.e2e.v5b_train import training_forward
from env.e2e import test_v5d as t
from unittest.mock import patch
from tempfile import TemporaryDirectory
from env.e2e.v5dt.release import require_units
import json


def main():
    base.precision()
    require_units()
    cfg=config()
    x=sample()
    torch.manual_seed(0)
    a=build(cfg)
    torch.manual_seed(0)
    old=base.build(base.config())
    for k,v in old.state_dict().items():assert torch.equal(a.state_dict()[k],v)
    print('common initialization identical',single_lock()['epoch'])
    with torch.no_grad():
        out=inference(activate(a),old.eval(),x)
        print('cross',len(out))
    r=val_records(cfg)[0]
    table,times=all64((r['token'], r['path'],out['single_candidates'][0],out['single_traj_40'][0]))
    print('val protocol', table.shape, times.shape,auc(np.arange(4),np.array([0,0,1,1])))
    v4=t.V4Dataset
    with patch.object(t, 'V4Dataset', lambda cfg,split:v4(dict(cfg,index=config()['index']),split)):
        y=t.labels()
    opt=make_optimizer(a,cfg)
    def update(net,optimizer,seed):
        torch.manual_seed(seed)
        net.train()
        x['keep_history']=keep_history(1,torch.Generator().manual_seed(seed))
        optimizer.zero_grad(set_to_none=True)
        loss=training_forward(net,x,y,cfg)[2]
        loss.backward()
        optimizer.step()
        return float(loss.detach())
    print('pre resume',update(a,opt,3))
    with TemporaryDirectory(dir='work_dirs/e2e/navsim_v5d_temporal') as td:
        path=Path(td)
        save_checkpoint(path/'best.ckpt',a.state_dict())
        save_checkpoint(path/'last.ckpt',dict(optimizer=opt.state_dict(),raw=a.state_dict(),ema=a.state_dict(),
        epoch=1,step=2660,release={},config=cfg,best_sha256=sha(path/'best.ckpt'),curve=[dict(epoch=1,step=2660,val_score=.75)]))
        (path/'iterations.jsonl').write_text(''.join(json.dumps(dict(step=i+1))+'\n' for i in range(2661)))
        net,ema=build(cfg),build(cfg)
        opt2=make_optimizer(net,cfg)
        with patch('torch.distributed.barrier'):
            assert resume_epoch(path,cfg,{},net,ema,opt2,0)==1
        assert len((path/'iterations.jsonl').read_text().splitlines())==2660
        assert update(a,opt,4)==update(net,opt2,4)
        assert all(torch.equal(v,net.state_dict()[k]) for k,v in a.state_dict().items())
        print('synthetic resume optimizer/model identical')
    print('PASS')


if __name__ == '__main__':
    main()
