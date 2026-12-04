"""Exercise actual corrected geometry functions against independent references.

CPU-only by default; --ppu also checks the deployed accelerator. No weights,
optimizer, calibration fit or data mutation. Real camera metadata is read-only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from mmdet3d.models.fbbev.detectors.bev_planner import BEVPlanner
from mmdet3d.models.fbbev.view_transformation.forward_projection.view_transformer import LSSViewTransformerFunction

ROOT = Path(__file__).resolve().parents[2]



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ppu', action='store_true')
    ap.add_argument('--camera', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(21)
    camera = torch.load(args.camera,weights_only=True)
    grid = dict(x=[-51.2,51.2,.8],y=[-51.2,51.2,.8],z=[-5.,3.,8.],depth=[1.,60.,.5])
    projection = LSSViewTransformerFunction(grid,(256,704))
    report = dict(torch_version=torch.__version__,devices=['cpu','cuda'] if args.ppu else ['cpu'],cases=[])
    for device in report['devices']:
        for batch in (1,8):
            for augmentation in ('identity','rotate_scale'):
                cam=[x.repeat(batch,*([1]*(x.ndim-1))) for x in camera]
                if augmentation=='rotate_scale':
                    c,s=np.cos(.27),np.sin(.27)
                    cam[-1][:]=torch.tensor([[c,-s,0],[s,c,0],[0,0,1]])*1.08
                # Independent NumPy einsum reference, not model matmul code.
                r,t,k,pr,pt,bda=[x.numpy() for x in cam]
                points=projection.frustum.numpy()[None,None]-pt[:,:,None,None,None,:]
                points=np.einsum('bnij,bndhwj->bndhwi',np.linalg.inv(pr),points)
                points[...,:2]*=points[...,2:3]
                points=np.einsum('bnij,bndhwj->bndhwi',r @ np.linalg.inv(k),points)+t[:,:,None,None,None,:]
                ref=np.einsum('bij,bndhwj->bndhwi',bda,points)
                actual=projection.get_lidar_coor(*[x.to(device) for x in cam]).cpu().numpy()
                error=float(np.max(np.abs(actual-ref)))
                assert error<1e-4,(device,batch,augmentation,error)
                report['cases'].append(dict(op='actual_get_lidar_coor',device=device,batch=batch,augmentation=augmentation,max_abs_error=error))
        # Invoke actual history method. The test reducers select the previous
        # BEV so an identity warp must reproduce the preceding frame spatially.
        c=2
        time_conv=nn.Conv2d(c+1,c,1,bias=False)
        cat_conv=nn.Conv2d(c*2,c,1,bias=False)
        with torch.no_grad():
            time_conv.weight.zero_(); cat_conv.weight.zero_()
            for i in range(c):
                time_conv.weight[i,i,0,0]=1
                cat_conv.weight[i,c+i,0,0]=1
        model=nn.Module()
        attributes=dict(align_prev_bev=False,history_bev=None,history_cat_num=1,
            history_keyframe_time_conv=time_conv.to(device), history_keyframe_cat_conv=cat_conv.to(device),
            single_bev_num_channels=c,history_cam_sweep_freq=.5,interpolation_mode='bilinear',do_history=True,
            forward_projection=projection.to(device))
        for name,value in attributes.items():
            setattr(model,name,value)
        first=torch.randn(1,c,128,128,device=device)
        second=torch.randn_like(first)
        meta=[dict(sequence_group_idx=0,start_of_sequence=True,curr_to_prev_ego_rt=torch.eye(4))]
        bda=torch.eye(3,device=device)[None]
        with torch.no_grad():
            y1=BEVPlanner.fuse_history(model,first,meta,bda)
            meta[0]['start_of_sequence']=False
            y2=BEVPlanner.fuse_history(model,second,meta,bda)
        error=max(float((y1-first).abs().max()),float((y2-first).abs().max()))
        assert error<1e-4,(device,'history_identity',error)
        report['cases'].append(dict(op='actual_fuse_history_identity',device=device,batch=1,max_abs_error=error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
