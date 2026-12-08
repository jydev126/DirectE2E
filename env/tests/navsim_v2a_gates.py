"""Gate 1: physical geometry, masks, hashes, pruning, preprocessing and PPU precision."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
from env.navsim.data import NavtrainDataset,features,sensor_config,HISTORY
from env.navsim.visual_config import visual_identity,validate_visual_checkpoint
from env.navsim.agent import DirectE2EAgent
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.fbbev.view_transformation.navsim_projection import NativeLSS,align_history
from mmdet3d.models.fbbev.view_transformation.fb_mmp_projection import project_points,DepthAwareBackwardProjection
from mmdet3d.models.fbbev.planner_head.mmp_geometry import sample_bev
from mmdet3d.models.fbbev.planner_head.navsim_losses import geometry
from mmdet3d.models.fbbev.aux_heads.navsim_aux_heads import NavsimAuxHeads
import os,pickle,zlib
from navsim.common.dataclasses import AgentInput,Scene


def geometry_gate(device):
    point=torch.tensor([30.,5.,0.],device=device)
    lss=NativeLSS().to(device)
    r=torch.tensor([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],device=device)
    ext=torch.eye(4,device=device).expand(1,8,4,4).clone(); ext[:,:,:3,:3]=r
    intrinsic=torch.tensor([[100.,0.,7.5-100*5/30],[0.,100.,7.5],[0.,0.,1.]],device=device).expand(1,8,3,3).clone()
    xyz=lss.coordinates(intrinsic,ext)
    assert torch.allclose(xyz[0,:,58,0,0],point.expand(8,3),atol=1e-5)
    context=torch.zeros(1,8,80,16,44,device=device); context[:,:,:,0,0]=1
    depth=torch.zeros(1,8,118,16,44,device=device); depth[:,:,58,0,0]=1
    bev=lss(context,depth,intrinsic,ext)
    assert bev[0,0].argmax().item()==74*128+92
    sampled=sample_bev(bev,point[:2].reshape(1,1,2)).item() if bev.size(1)==1 else sample_bev(bev,point[:2].reshape(1,1,2))[0,0,0].item()
    # (30,5) is a cell corner. Bilinear sampling legitimately reads 1/4 peak.
    assert abs(sampled-2)<1e-4
    assert abs(sample_bev(bev,torch.tensor([[[30.25,5.25]]],device=device))[0,0,0].item()-8)<1e-4
    coarse=torch.zeros(1,1,64,64,device=device); coarse[0,0,37,46]=1
    dense=torch.nn.functional.interpolate(coarse,size=(128,128),mode='bilinear',align_corners=False)
    assert dense[0,0,74,92] == dense.max() and float(dense.max()) == .5625
    eye=torch.eye(3,device=device)
    params=(ext[...,:3,:3],ext[...,:3,3],intrinsic,eye.expand(1,8,3,3),torch.zeros(1,8,3,device=device),eye[None])
    uv,d=project_points(point,params); assert (uv-7.5).abs().max()<1e-4 and (d-30).abs().max()<1e-4
    warped,mask=align_history(bev,torch.eye(4,device=device)[None]); assert torch.equal(warped,bev) and mask.all()
    # Also exercise the legacy singleton PPU guard without changing v1 multi-camera behavior.
    from mmdet3d.models.fbbev.view_transformation.forward_projection.view_transformer import LSSViewTransformerFunction
    legacy=LSSViewTransformerFunction(dict(x=[-16,48,.5],y=[-32,32,.5],z=[-5,3,8],depth=[1,60,.5]),(256,704))
    legacy.frustum=torch.tensor([[[[7.5,7.5,30.]]]])
    single=legacy.get_lidar_coor(ext[:,:1,:3,:3],ext[:,:1,:3,3],intrinsic[:,:1],eye.reshape(1,1,3,3),torch.zeros(1,1,3,device=device),eye[None])
    assert torch.allclose(single.reshape(3),point,atol=1e-5)
    labels=dict(future_boxes=torch.zeros(1,32,8,5,device=device),future_valid=torch.zeros(1,32,8,dtype=torch.bool,device=device),
                sdf=torch.full((1,288,288),-10.,device=device),has_valid_map=torch.ones(1,dtype=torch.bool,device=device))
    path=torch.tensor([0.,40.],device=device).expand(1,1,8,2).clone().requires_grad_()
    geo=geometry(path,labels)
    assert not geo['valid_road'].any() and not geo['dac'].any() and not geo['dac_valid'].any()
    gradient=torch.autograd.grad(geo['road'].sum(),path)[0]
    assert geo['road'].item()==0 and torch.count_nonzero(gradient)==0
    collision=[]
    for xy in ([4.,0.],[1.5,2.]):
        labels['future_boxes'][0,0]=torch.tensor([*xy,2.,2.,0.],device=device)
        labels['future_valid'][0,0]=True
        stopped=torch.zeros(1,1,8,2,device=device,requires_grad=True)
        result=geometry(stopped,labels)
        assert result['coll'].item()>0 and not result['nc'].item()
        torch.autograd.grad(result['coll'].sum(),stopped)
        collision.append(result['coll'].item())
    return dict(peak_yx=[74,92],corner_sample=sampled,peak=8.,backward_upsample_peak_yx=[74,92],backward_upsample_peak=.5625,singleton_max_error=float((single.reshape(3)-point).abs().max()),
                outside_road_loss=0.,outside_gradient=0.,unknown_dac_masked=True,stopped_front_side_collision=collision)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,required=True); p.add_argument('--index',type=Path,required=True)
    p.add_argument('--anchors',type=Path,required=True); p.add_argument('--nuimages',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); torch.manual_seed(0)
    from env.navsim.device_guard import initialize_guard
    device_proof=initialize_guard()
    result=dict(device_proof=device_proof,cpu=geometry_gate('cpu'),ppu=geometry_gate('cuda'))
    cfg=json.loads(a.config.read_text()); resolved,sha=visual_identity(cfg['visual_config'])
    checkpoint=dict(config=cfg,resolved_visual_config=resolved,visual_config_sha256=sha)
    validate_visual_checkpoint(checkpoint)
    changed=copy.deepcopy(checkpoint); changed['resolved_visual_config']['mean'][0]+=1
    try: validate_visual_checkpoint(changed)
    except ValueError: pass
    else: raise AssertionError('Modified normalization accepted')
    changed=copy.deepcopy(checkpoint); changed['visual_config_sha256']='0'*64
    try: validate_visual_checkpoint(changed)
    except ValueError: pass
    else: raise AssertionError('Modified hash accepted')
    result['visual_hash']=dict(pass_valid=True,reject_tampered=True,sha256=sha)
    dataset=NavtrainDataset(a.index,os.environ['OPENSCENE_DATA_ROOT'],'train')
    x,gt=dataset[0]; token,blob=dataset.db.execute('SELECT token,data FROM scenes WHERE rowid=?',(dataset.ids[0],)).fetchone()
    history,target=pickle.loads(zlib.decompress(blob))
    agent_input=AgentInput.from_scene_dict_list(history,dataset.blobs,HISTORY,sensor_config())
    official=features(agent_input)
    assert all(torch.equal(x[k],official[k]) for k in x)
    result['preprocessing_max_difference']=0
    model=NavsimPlannerV2A(cfg['visual_config'],torch.from_numpy(np.load(a.anchors)))
    result['initialization']=model.load_nuimages(a.nuimages)
    checkpoint['ema']=model.state_dict()
    count=[0]
    original=NavsimAuxHeads.forward
    def hook(self,*args,**kwargs):
        count[0]+=1; return original(self,*args,**kwargs)
    with patch('env.navsim.agent.torch.load',return_value=checkpoint),patch.object(NavsimAuxHeads,'forward',hook):
        agent=DirectE2EAgent('unused.pth'); agent.initialize()
        assert not hasattr(agent.planner,'aux_heads')
        first=agent.compute_trajectory(agent_input).poses
        second=agent.compute_trajectory(agent_input).poses
        assert np.array_equal(first,second) and count[0]==0
    result['auxiliary_calls']=count[0]; result['physical_pruning']=True; result['stateless_repeat_max_difference']=0
    inputs={k:v[None].cuda() for k,v in x.items()}
    del model,checkpoint
    with torch.inference_mode():
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cuda.matmul.allow_tf32=False; off=agent.planner(inputs,return_details=True)
        torch.backends.cuda.matmul.allow_tf32=True; on=agent.planner(inputs,return_details=True)
        differences={key:float((off[key]-on[key]).abs().max()) for key in ('poses','z_safe','z_im')}
        differences['all_proposals']=float((off['layers'][-1]['traj']-on['layers'][-1]['traj']).abs().max())
    enabled=max(differences.values())<1e-3 and all(np.isfinite(list(differences.values())))
    result['tf32']=dict(max_differences=differences,enabled=enabled,reason='below 1e-3' if enabled else 'FP32 retained: threshold exceeded')
    result['token']=token
    (a.out/'gate1.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))


if __name__=='__main__': main()
