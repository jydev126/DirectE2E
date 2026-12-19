"""Four-card 5090 training inputs and models. No legacy label reader."""
import os
from pathlib import Path
import numpy as np
import torch
from .io import ROOT,read,sha
from .data import V41Dataset,collate_labels
from . import losses
from .heads.v3_sampling import DeterministicSampling

def setup(k, rank):
    assert torch.cuda.device_count()==4
    torch.cuda.set_device(rank)
    info=torch.cuda.get_device_properties(rank)
    assert '5090' in info.name
    uuid=str(info.uuid).lower().removeprefix('gpu-')
    assert uuid==os.environ['EXPECTED_UUIDS'].split(',')[rank].lower().removeprefix('gpu-'),uuid
    from env.e2e.v5b_common import precision
    if k in 'dt':
        from env.e2e.v5d_common import precision
    precision()
    return torch.device('cuda',rank), uuid

def build(k,cfg):
    if k=='c':
        from env.e2e.v5c_train import build as make
    elif k=='d':
        from env.e2e.v5d_common import build as make
    elif k=='t':
        from env.e2e.v5dt.common import build as make
    else:
        from env.e2e.v4l_runtime import build_model as make
        if k=='n':
            from env.e2e.navcart.model import build_model as make
        if k=='a':
            from env.e2e.v4a_runtime import build as make
        if k=='v':
            from env.e2e.v4_runtime import build as make
            return make(cfg,cfg['nuimages'])
        if k=='p':
            from env.e2e.v4p1_runtime import build as make
    return make(cfg)

class Inputs(V41Dataset):
    def __init__(self,k,cfg,split):
        super().__init__(cfg,split)
        self.k=k
        self.split=split
        self.train=split=='train'
        if k=='l':
            self.front_hw=tuple(cfg['v4l']['front_hw'])
            self.other_hw=tuple(cfg['v4l']['other_hw'])
        elif k=='a':
            self.hw=tuple(cfg['v4a']['front_hw'])
        elif k in 'cd':
            cache=Path(cfg['cache_dir'])
            pack=read(cache/f'full_{split}.json')
            assert pack['binding']==sha(cache/'identity.json')
            self.records=pack['records']
            assert len(self.records)==len(self)
            assert all(r['token']==self.tokens[i] and r['index']==i for i,r in enumerate(self.records))
    def __getitem__(self,i):
        if self.k in 'cd':
            tok,h,target=self.record(i)
            assert tok==self.records[i]['token']
            if self.k=='c':
                from env.e2e.build_v5b_cache import read_packed,frame_path
                x=read_packed(frame_path(self.split,tok),tok)
            else:
                from env.e2e.build_v5d_cache import load_frame
                x=load_frame(self.split,self.records[i])
            x.update(ego_status=np.asarray(h[-1]['ego_dynamic_state'],np.float32),
                     command=np.asarray(h[-1]['driving_command'],np.float32))
            return x,self.labels(i,torch.from_numpy(target)) if self.train else (i,target)
        if self.k=='l':
            from env.e2e.v4l_data import V4LDataset
            return V4LDataset.__getitem__(self,i)
        if self.k=='a':
            from env.e2e.v4a_data import V4ADataset
            return V4ADataset.__getitem__(self,i)
        if self.k=='n':
            from env.e2e.navcart.model import Dataset
            return Dataset.__getitem__(self,i)
        return super().__getitem__(i)

def move(batch,device):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

def forward(k,net,x):
    if k in 'cdt':
        return net(**x)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=k in 'ln'):
        return net(x,return_details=True)

def objective(k,net,x,y,cfg):
    model=net.module
    with DeterministicSampling():
        pred=forward(k,net,x)
        raw=losses.generation_losses(pred,y)
        raw['scorer']=losses.scorer_loss(pred,y,x['ego_status'])
        if k not in 'cdt':
            if k in 'ln':
                depth=model.compute_depth_loss(y['gt_depth_front'],y['gt_depth_other'],tuple(d.float() for d in pred['depth']))
            else:
                depth=model.compute_depth_loss(y['gt_depth'],pred['depth'])
            raw['depth']=depth/model.depth_net.loss_depth_weight
        total=sum(raw[n]*w for n,w in cfg['loss_weights'].items())
        if k=='p':
            from mmdet3d.models.fbbev.planner_head.v4p1_losses import progress_loss
            raw['progress']=progress_loss(pred,y['target'],cfg['rho'])
            total=total+cfg['w_loss_prog']*raw['progress']
    return total,raw,pred

def optimizer(model,cfg,k):
    main,backbone=[],[]
    for n,p in model.named_parameters():
        if p.requires_grad:
            (backbone if n.startswith('img_backbone.') and k not in 'cdt' else main).append(p)
    groups=[dict(params=main,lr=cfg['lr'])]
    if backbone:
        groups.append(dict(params=backbone,lr=cfg['backbone_lr']))
    return torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'])
