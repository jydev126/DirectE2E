"""Frozen final planning BEV vs identical untrained model, 1x1 probe only."""
import argparse
from collections import deque
import functools
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models import build_model
from env.tests.mmp_gates import config, initialized_model, ROOT
from env.runtime import digest


def make_targets(out):
    """Current raw annotations + existing SDF only; never regenerate SDF/OBB."""
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    import cv2
    out.mkdir(parents=True,exist_ok=True)
    nusc=NuScenes(version='v1.0-trainval',dataroot=str(ROOT/'data/nuscenes'),verbose=False)
    for split,n in [('train',28130),('val',6019)]:
        manifest=out/f'{split}.json'
        if manifest.exists(): continue
        infos=IndexedSerializedInfos(str(ROOT/f'data/nuscenes/bev-next-nuscenes_infos_{split}.pkl'))
        assert len(infos)==n
        geometry=ROOT/'work_dirs/fb_mmp'/('cache' if split=='train' else 'val_geometry')
        source=geometry/('train_drivable_sdf.dat' if split=='train' else 'drivable_sdf.dat')
        meta=json.loads((geometry/'manifest.json').read_text()); assert meta['complete']
        flags=torch.load(geometry/('train_pseudo_gt.pt' if split=='train' else 'future_obbs.pt'),weights_only=False,map_location='cpu')
        hm=flags['has_valid_map' if split=='train' else 'has_map'].numpy()
        sdf=np.memmap(source,mode='r',dtype=np.float16,shape=(n,288,288))
        dest=out/f'{split}.dat'; target=np.memmap(dest,mode='w+',dtype=np.uint8,shape=(n,2,128,128))
        for i,info in enumerate(infos):
            assert info['token']==meta['tokens'][i]
            rot=Quaternion(info['ego2global_rotation']).rotation_matrix; pos=np.asarray(info['ego2global_translation'])
            occupancy=np.zeros((128,128),np.uint8)
            for token in nusc.get('sample',info['token'])['anns']:
                ann=nusc.get('sample_annotation',token)
                if not ann['category_name'].startswith('vehicle.'): continue
                box=nusc.get_box(token); box.translate(-pos); box.rotate(Quaternion(info['ego2global_rotation']).inverse)
                # Actual projected OBB polygon, cell-centre rasterization.
                corners=box.bottom_corners()[:2].T
                lo=np.maximum(np.floor((corners.min(0)-[-16.,-32.])/.5).astype(int),0)
                hi=np.minimum(np.ceil((corners.max(0)-[-16.,-32.])/.5).astype(int),128)
                if np.any(hi<=lo): continue
                yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
                points=np.stack((-16.+(xx+.5)*.5,-32.+(yy+.5)*.5),-1)
                # Convex polygon cross-product inclusion, exact at BEV centres.
                edges=np.roll(corners,-1,axis=0)-corners
                rel=points[...,None,:]-corners
                cross=edges[:,0]*rel[...,1]-edges[:,1]*rel[...,0]
                inside=(cross>=-1e-6).all(-1)|(cross<=1e-6).all(-1)
                occupancy[lo[1]:hi[1],lo[0]:hi[0]] |= inside.astype(np.uint8)
            image=np.asarray(sdf[i],dtype=np.float32)
            road=(image[16:272:2,16:272:2]+image[17:273:2,16:272:2]+image[16:272:2,17:273:2]+image[17:273:2,17:273:2])*.25>0
            target[i,0]=occupancy; target[i,1]=road
            if i%1000==0: print('probe targets',split,i,flush=True)
        target.flush(); np.save(out/f'{split}_has_map.npy',hm)
        manifest.write_text(json.dumps(dict(frames=n,tokens=meta['tokens'],complete=True,source_sdf_sha256=digest(source),target_sha256=digest(dest),
            vehicle_definition='all current raw vehicle.* annotations, projected oriented footprint at exact cell centres',road_definition='bilinear existing true drivable SDF > 0 at exact 0.5m centres'),indent=2)+'\n')


class Streams:
    """Eight persistent scene slots; padded slots never contribute loss or IoU."""
    def __init__(self,ds):
        self.scenes=[]
        for i,info in enumerate(ds.data_infos):
            if not info['prev']: self.scenes.append([])
            self.scenes[-1].append(i)
        assert sum(map(len,self.scenes))==len(ds)
    def __iter__(self):
        pending=iter(self.scenes); active=[deque(next(pending,[])) for _ in range(8)]
        while any(active):
            batch=[]
            for slot in range(8):
                if not active[slot]: active[slot]=deque(next(pending,[]))
                batch.append((active[slot].popleft(),True) if active[slot] else (0,False))
            if not any(ok for _,ok in batch): break
            yield batch
            for slot in range(8):
                if not active[slot]: active[slot]=deque(next(pending,[]))


class Labels(Dataset):
    def __init__(self,ds,root,split):
        self.ds=ds; self.root=root; self.split=split; self.targets=None
        self.hm=np.load(root/f'{split}_has_map.npy')
        meta=json.loads((root/f'{split}.json').read_text()); assert meta['complete'] and meta['frames']==len(ds)
        assert meta['tokens']==[info['token'] for info in ds.data_infos]
    def __len__(self): return len(self.ds)
    def __getitem__(self,item):
        i,active=item
        if self.targets is None: self.targets=np.memmap(self.root/f'{self.split}.dat',mode='r',dtype=np.uint8,shape=(len(self.ds),2,128,128))
        return self.ds[i],torch.from_numpy(np.array(self.targets[i],dtype=np.float32)),torch.tensor([active,active and bool(self.hm[i])]),i


def dataset(split):
    cfg=config(); dc=dict(cfg.data.test)
    dc.update(ann_file=cfg.data.train.ann_file if split=='train' else cfg.data.test.ann_file,
              test_mode=True,sequences_split_num=1,load_fut_bbox_info=False)
    # Labels are already cached; probe extraction needs images/calibration alone.
    dc['pipeline']=[step.copy() for step in dc['pipeline'] if step['type'] not in ['LoadPointsFromFile','PointToMultiViewDepth']]
    dc['pipeline'][-1]['keys']=['img_inputs','mmp_command','mmp_gt','mmp_valid']
    return build_dataset(dc)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-targets',action='store_true')
    p.add_argument('--targets',type=Path,default=Path('work_dirs/fb_mmp/probe_targets'))
    p.add_argument('--model',choices=['final','initial']); p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args();os.chdir(ROOT);torch.set_num_threads(4)
    if a.prepare_targets: make_targets(a.targets);return
    assert a.model and a.out
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    cfg=config()
    if a.model=='final':
        model=build_model(cfg.model);cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        assert cp['iter']==10548 and cp['updates']==21108
        model.load_state_dict(cp['state_dict'],strict=True);model.cuda()
    else: model=initialized_model(cfg)
    model.requires_grad_(False);model.eval()
    assert all(not p.requires_grad for p in model.parameters())
    versions={name:t._version for name,t in model.state_dict(keep_vars=True).items()}
    torch.manual_seed(0);probe=torch.nn.Conv2d(256,2,1).cuda()
    assert sum(p.numel() for p in probe.parameters())==514
    optimizer=torch.optim.Adam(probe.parameters(),lr=1e-3)
    a.out.mkdir(parents=True,exist_ok=True)
    loaders={}
    for split in ['train','val']:
        ds=dataset(split);labelled=Labels(ds,a.targets,split)
        loaders[split]=DataLoader(labelled,batch_sampler=Streams(ds),num_workers=4,collate_fn=functools.partial(collate,samples_per_gpu=8))
    logs=[]
    with (a.out/'training.jsonl').open('x',buffering=1) as log:
        for epoch in [1,2]:
            model.history_bev=None;probe.train();seen=np.zeros(28130,np.int32)
            for step,(inputs,target,valid,index) in enumerate(loaders['train'],1):
                data=scatter(inputs,[0])[0];target=target.cuda();valid=valid.cuda()
                with torch.no_grad(): bev=model.extract_img_bev_feat(data['img_inputs'],data['img_metas'])['img_bev_feat'][0].detach()
                assert bev.shape==(8,256,128,128) and not bev.requires_grad and not model.training
                optimizer.zero_grad(set_to_none=True)
                loss=(F.binary_cross_entropy_with_logits(probe(bev),target,reduction='none')*valid[:,:,None,None]).sum()/(valid.sum()*128*128)
                assert torch.isfinite(loss);loss.backward();optimizer.step()
                assert all(p.grad is None for p in model.parameters())
                ids=np.asarray(index);ok=valid[:,0].cpu().numpy();seen[ids[ok]]+=1
                if step%100==0 or step==1:
                    row=dict(epoch=epoch,step=step,loss=float(loss));log.write(json.dumps(row)+'\n');print(row,flush=True)
            assert (seen==1).all(), np.unique(seen,return_counts=True)
            logs.append(dict(epoch=epoch,unique_frames=int((seen==1).sum())))
    model.history_bev=None;probe.eval();intersection=torch.zeros(2,device='cuda',dtype=torch.float64);union=intersection.clone();seen=np.zeros(6019,np.int32)
    with torch.no_grad():
        for inputs,target,valid,index in loaders['val']:
            data=scatter(inputs,[0])[0];target=target.cuda().bool();valid=valid.cuda()[:,:,None,None]
            bev=model.extract_img_bev_feat(data['img_inputs'],data['img_metas'])['img_bev_feat'][0].detach()
            predicted=probe(bev)>0
            intersection+=((predicted&target)&valid).sum((0,2,3));union+=((predicted|target)&valid).sum((0,2,3))
            ids=np.asarray(index);seen[ids[valid[:,0,0,0].cpu().numpy()]]+=1
    assert (seen==1).all()
    assert versions=={name:t._version for name,t in model.state_dict(keep_vars=True).items()}
    result=dict(model=a.model,seed=0,train_epochs=logs,val_frames=6019,trainable_parameters=514,
                backbone_frozen=True,model_eval=True,feature_extraction_no_grad=True,
                initialization_sha256=digest(cfg.model.img_backbone.init_cfg.checkpoint),
                checkpoint_sha256=digest(a.checkpoint) if a.model=='final' else None,
                vehicle_iou=float(intersection[0]/union[0]),drivable_iou=float(intersection[1]/union[1]),
                intersection=intersection.cpu().tolist(),union=union.cpu().tolist())
    torch.save(dict(state_dict=probe.state_dict(),meta=result),a.out/'probe.pth')
    (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
