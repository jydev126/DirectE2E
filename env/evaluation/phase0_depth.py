"""Real training sample projection and gradient audit; never updates weights."""
import argparse
import copy
import json
import sys
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import atomic_json, load_config, digest
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.pipelines import Compose
from mmdet3d.models import build_model


def matrix(row, prefix):
    t=np.eye(4)
    t[:3,:3]=Quaternion(row[prefix+'_rotation']).rotation_matrix
    t[:3,3]=row[prefix+'_translation']
    return t


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--figure',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);a.figure.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    cfg=load_config(a.config); dc=copy.deepcopy(cfg.data.train);dc.pipeline=[]
    ds=build_dataset(dc)
    selected=[0,4000,14000,24000]
    steps=[copy.deepcopy(s) for s in cfg.train_pipeline if s.type in
           ['PrepareImageInputs','LoadAnnotationsBEVDepth','LoadPointsFromFile','PointToMultiViewDepth','LoadGTPlaner']]
    pipe=Compose(steps)
    results=[];samples=[]
    for idx in selected:
        data=ds.get_data_info(idx);ds.pre_pipeline(data);data=pipe(data);samples.append(data)
        info=data['curr'];raw=np.fromfile(data['pts_filename'],dtype=np.float32).reshape(-1,5)[:,:3].astype(np.float64)
        global_points=np.c_[raw,np.ones(len(raw))]@(matrix(info,'ego2global')@matrix(info,'lidar2ego')).T
        fig,axs=plt.subplots(2,3,figsize=(18,5.8),layout='constrained')
        cameras=[]
        for c,name in enumerate(data['cam_names']):
            cam=info['cams'][name]
            pc=(global_points@np.linalg.inv(matrix(cam,'ego2global')@matrix(cam,'sensor2ego')).T)[:,:3]
            uvz=pc@np.asarray(cam['cam_intrinsic']).T
            uv=uvz[:,:2]/uvz[:,2:]
            scale,dims,crop,flip,rotate=data['img_augs'][name]
            assert rotate==0
            expected=uv*scale-np.array(crop[:2])
            if flip:expected[:,0]=704-expected[:,0]
            # Also audit PIL pixel-centre convention separately from the annotation convention.
            pil=(uv+.5)*(np.array(dims)/[1600,900])-.5-np.array(crop[:2])
            if flip:pil[:,0]=703-pil[:,0]
            # Reproduce actual float32 coordinates to measure numerical error independently.
            pe=data['points'].tensor[:,:3]
            cam_rt=torch.tensor(matrix(cam,'ego2global'),dtype=torch.float32)@torch.tensor(matrix(cam,'sensor2ego'),dtype=torch.float32)
            rt=torch.inverse(cam_rt)@torch.tensor(matrix(info,'ego2global'),dtype=torch.float32)
            k=torch.eye(4);k[:3,:3]=data['img_inputs'][3][c]
            transform=k@rt
            actual=pe@transform[:3,:3].T+transform[:3,3]
            actual=torch.cat([actual[:,:2]/actual[:,2:],actual[:,2:]],-1)
            actual=actual@data['img_inputs'][4][c].T+data['img_inputs'][5][c]
            actual=actual.numpy()
            pixels=np.rint(expected).astype(np.int64)
            valid=(pixels[:,0]>=0)&(pixels[:,0]<704)&(pixels[:,1]>=0)&(pixels[:,1]<256)&(pc[:,2]>=1)&(pc[:,2]<60)
            oracle=np.full((256,704),np.inf)
            np.minimum.at(oracle,(pixels[valid,1],pixels[valid,0]),pc[valid,2]);oracle[~np.isfinite(oracle)]=0
            target=data['gt_depth'][c].numpy();common=(oracle>0)&(target>0)
            cameras.append(dict(name=name,augmentation=dict(scale=scale,dimensions=list(dims),crop=list(crop),flip=bool(flip)),
                valid_pixels=int((target>0).sum()),valid_fraction=float((target>0).mean()),
                projection_float32_vs_float64_max_px=float(np.max(np.abs(actual[valid,:2]-expected[valid]))),
                projection_float32_vs_float64_rms_px=float(np.sqrt(np.mean((actual[valid,:2]-expected[valid])**2))),
                valid_support_disagreement=int(np.logical_xor(oracle>0,target>0).sum()),
                common_depth_median_abs_m=float(np.median(np.abs(oracle[common]-target[common]))),
                pil_center_convention_max_px=float(np.max(np.abs(pil[valid]-expected[valid])))))
            ax=axs.flat[c];ax.imshow(data['canvas'][c]);ys,xs=np.nonzero(target)
            ax.scatter(xs,ys,c=target[ys,xs],s=.5,cmap='turbo',vmin=1,vmax=60)
            ax.set_title(f'{name}: {100*(target>0).mean():.2f}% depth');ax.axis('off')
        fig.savefig(a.figure/f'depth_train_{idx}.png',dpi=140);plt.close(fig)
        results.append(dict(index=idx,token=info['token'],cameras=cameras))
    output=dict(samples=results,gradients=[],checkpoint_sha256=digest(a.checkpoint),script_sha256=digest(__file__))
    atomic_json(a.out/'depth_audit.json',output)
    for stage in ['nuimages_initialization_train','nuimages_initialization_eval','final_ema']:
        torch.manual_seed(0)
        model=build_model(cfg.model)
        if stage.startswith('nuimages_initialization'):model.init_weights()
        else:
            cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
            model.load_state_dict({k.removeprefix('module.'):v for k,v in cp['state_dict'].items()},strict=True);del cp
        model.cuda()
        if stage.endswith('_train'):model.train()
        else:model.eval()
        model.do_history=True
        shared=[(n,p) for n,p in model.named_parameters() if p.requires_grad and n.startswith(('img_backbone.','img_neck.','depth_net.'))]
        for idx,data in zip(selected[:2],samples[:2]):
            model.history_bev=None;model.planner_head.reset_memory()
            imgs=[t[None].cuda() for t in data['img_inputs']]
            meta=copy.deepcopy(data);meta['start_of_sequence']=True
            feat=model.extract_img_bev_feat(imgs,[meta])
            depth=model.depth_net.get_depth_loss(data['gt_depth'][None].cuda(),feat['depth'])['loss_depth']
            out=model.planner_head(feat,[data['gt_ego_lcf_feat'].cuda()],[data['gt_ego_fut_cmd'].cuda()],img_metas=[meta])
            plan=model.planner_head.loss([data['gt_ego_fut_trajs'].cuda()],[data['gt_ego_fut_cmd'].cuda()],
                    [data['gt_ego_fut_masks'].cuda()],out)['loss_plan_reg']
            gs={}
            for name,loss in [('depth',depth),('planning',plan)]:
                grad=torch.autograd.grad(loss,[p for _,p in shared],retain_graph=True,allow_unused=True)
                assert torch.isfinite(loss) and all(g is None or torch.isfinite(g).all() for g in grad)
                by={}
                for (n,_),g in zip(shared,grad):
                    if g is not None:by.setdefault(n.split('.')[0],[]).append(g.detach().float().square().sum())
                gs[name]={k:float(torch.stack(v).sum().sqrt()) for k,v in by.items()}
            model.zero_grad(set_to_none=True);(depth+plan).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            down=model.depth_net.get_downsampled_gt_depth(data['gt_depth'][None].cuda())
            row=dict(stage=stage,index=idx,depth_loss=float(depth.detach()),planning_loss=float(plan.detach()),
                     valid_depth_feature_fraction=float((down.sum(-1)>0).float().mean()),gradient_norms=gs,
                     note=('train-mode BN/dropout' if model.training else 'eval-mode BN/dropout')+', full backward; no optimizer update')
            output['gradients'].append(row);atomic_json(a.out/'depth_audit.json',output);print(row,flush=True)
            del feat,out,depth,plan
        del model;torch.cuda.empty_cache()
    print('DONE',flush=True)


if __name__=='__main__':main()
