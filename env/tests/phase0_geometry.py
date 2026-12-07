"""Isolated loss specification and executable Phase 0 tests, not a training head.

Coordinates: x forward, y left, metres, yaw counterclockwise. Inputs are cumulative
positions in the current ego frame. All K modes receive safety loss. No GT yaw
is used for the predicted ego body. Actor yaw must come from valid future boxes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F


def prefix_valid(mask):
    return mask.bool().long().cumprod(-1).bool()


def circles(path, valid, length=4.084, width=1.85, center_offset=1.485793):
    valid = prefix_valid(valid)
    path = torch.where(valid[:, None, :, None], path, torch.zeros_like(path))
    delta = torch.diff(path, dim=-2, prepend=torch.zeros_like(path[..., :1, :]))
    moving = delta.square().sum(-1) > 1e-8
    # Carry the preceding valid heading at rest; atan2 is never evaluated at 0,0.
    headings = []
    prev = torch.zeros_like(path[..., 0, 0])
    for t in range(path.shape[-2]):
        dx = torch.where(moving[..., t], delta[..., t, 0], torch.ones_like(prev))
        dy = torch.where(moving[..., t], delta[..., t, 1], torch.zeros_like(prev))
        angle = torch.atan2(dy, dx)
        # Smoothly preserve heading below 0.25 m per sample. Otherwise an
        # infinitesimal displacement from rest can rotate a whole car instantly.
        u=(delta[...,t,:].square().sum(-1)/.25**2).clamp(0,1)
        blend=u.square()*(3-2*u)
        difference=torch.atan2((angle-prev).sin(),(angle-prev).cos())
        prev=prev+blend*difference
        headings.append(prev)
    yaw = torch.stack(headings, -1)
    direction = torch.stack([yaw.cos(), yaw.sin()], -1)
    offsets = path.new_tensor([-.375, -.125, .125, .375])*length + center_offset
    centers = path[..., None, :] + direction[..., None, :]*offsets[:, None]
    radius = float(np.hypot(length/8, width/2))
    return centers, radius, valid


def collision_loss(path, valid, boxes, box_valid, margin=.2):
    """boxes [B,A,T,5]: cx,cy,length,width,yaw; genuine future masks required."""
    centers, radius, valid = circles(path, valid)
    good = box_valid.bool() & torch.isfinite(boxes).all(-1) & (boxes[..., 2:4] > 0).all(-1)
    boxes = torch.where(good[..., None], boxes, torch.zeros_like(boxes))
    rel = centers[:, :, None] - boxes[:, None, :, :, None, :2]
    yaw = boxes[:, None, :, :, None, 4]
    x = rel[..., 0]*yaw.cos()+rel[..., 1]*yaw.sin()
    y = -rel[..., 0]*yaw.sin()+rel[..., 1]*yaw.cos()
    xy = torch.stack([x,y], -1)
    # Deterministic one-sided subgradient at exact center/face ties.
    signs = torch.where(xy >= 0, 1., -1.)
    q = xy*signs - boxes[:, None, :, :, None, 2:4]/2
    exterior = torch.linalg.vector_norm(q.clamp_min(0), dim=-1)
    interior = q.max(-1).values.clamp_max(0)
    clearance = exterior+interior-radius
    penalty = F.relu(margin-clearance).square()
    mask = valid[:, None, None, :, None] & good[:, None, :, :, None]
    return torch.where(mask, penalty, torch.zeros_like(penalty)).sum()/mask.expand_as(penalty).sum().clamp_min(1)


def make_sdf(drivable, resolution):
    """Positive in road, negative outside; distance in metres, no fake map fallback."""
    return (distance_transform_edt(drivable)-distance_transform_edt(~drivable))*resolution


def road_loss(path, valid, sdf, known, resolution=.25, lower=(-50.,-50.), margin=.2):
    centers, radius, valid = circles(path, valid)
    b,k,t,c,_ = centers.shape
    h,w = sdf.shape[-2:]
    lower = path.new_tensor(lower)
    # Raster convention [y,x], cell centres at lower + resolution/2.
    pix = (centers-lower)/resolution-.5
    norm = pix/path.new_tensor([w-1,h-1])*2-1
    support = (pix >= 0).all(-1) & (pix < path.new_tensor([w-1,h-1])).all(-1)
    support &= centers.norm(dim=-1)+radius <= 50
    support &= path.norm(dim=-1)[..., None] <= 50
    grid = norm.reshape(b,k*t*c,1,2)
    # Border extrapolation is never accepted as evidence of road validity.
    values = F.grid_sample(sdf[:,None], grid, align_corners=True, padding_mode='border').reshape(b,k,t,c)
    coverage = F.grid_sample(known[:,None].to(path), grid, align_corners=True).reshape(b,k,t,c)
    mask = support & (coverage >= 1-1e-6) & valid[:,None,:,None]
    cost = F.relu(radius+margin-values).square()
    return torch.where(mask,cost,torch.zeros_like(cost)).sum()/mask.sum().clamp_min(1)


def imitation_loss(path, gt, valid):
    valid = prefix_valid(valid)
    path = torch.where(valid[:,None,:,None], path, torch.zeros_like(path))
    gt = torch.where(valid[:,:,None],gt,torch.zeros_like(gt))
    dpath = torch.diff(path,dim=-2,prepend=torch.zeros_like(path[...,:1,:]))
    dgt = torch.diff(gt,dim=-2,prepend=torch.zeros_like(gt[...,:1,:]))
    weight = valid[:,None,:,None]
    score = ((path-gt[:,None]).abs()*weight).sum((-1,-2))
    best = score.detach().argmin(-1)
    losses = (((path-gt[:,None]).abs()+(dpath-dgt[:,None]).abs())*weight).sum((-1,-2))
    return losses[torch.arange(len(path),device=path.device),best].sum()/(valid.sum()*2).clamp_min(1), best


def run(device):
    dtype = torch.float64 if device == 'cpu' else torch.float32
    def tensor(v): return torch.tensor(v,device=device,dtype=dtype)
    valid = torch.ones((1,6),device=device,dtype=torch.bool)
    x = tensor([2,4,6,8,10,12])
    path = torch.stack([x,torch.zeros_like(x)],-1)[None,None]
    boxes = tensor([[[[9.,1.,4.,2.,0.]]*6]])
    bv = torch.ones((1,1,6),device=device,dtype=torch.bool)
    rows = {}
    def check(name,p,fn,sign_axis=None,sign=None,zero=False):
        p = p.clone().requires_grad_(True)
        loss = fn(p)
        grad, = torch.autograd.grad(loss,p)
        assert torch.isfinite(loss) and torch.isfinite(grad).all(), name
        after = fn(p.detach()-.01*grad).item()
        if zero:
            assert loss.item() == 0 and torch.count_nonzero(grad) == 0, name
        else:
            assert loss.item()>0 and grad.norm()>0 and after<loss.item(), name
            if sign_axis is not None: assert sign*grad[...,sign_axis].sum()>0, name
        rows[name] = dict(loss=loss.item(),grad_norm=grad.norm().item(),
                          gradient_sum=grad.sum((0,1,2)).tolist(),after_descent=after)
    check('vehicle_collision',path,lambda p:collision_loss(p,valid,boxes,bv),1,1)
    far=boxes.clone();far[...,1]=8
    check('vehicle_clear',path,lambda p:collision_loss(p,valid,far,bv),zero=True)
    check('invalid_actor_nan',path,lambda p:collision_loss(p,valid,boxes*float('nan'),bv*False),zero=True)
    check('invalid_future',path,lambda p:collision_loss(p,valid*False,boxes,bv),zero=True)
    turned=boxes.clone();turned[...,4]=np.pi/2
    check('rotated_vehicle',path,lambda p:collision_loss(p,valid,turned,bv))
    for label,dx in [('rear_clip',-.9),('front_clip',3.6)]:
        clip=boxes.clone();clip[0,0,:,:2]=path[0,0]+tensor([dx,.8]);clip[...,2:4]=.5
        check(label,path,lambda p:collision_loss(p,valid,clip,bv))
    stopped=torch.zeros_like(path)
    stationary_box=boxes.clone();stationary_box[...,:2]=tensor([2.5,.8])
    check('stationary_heading_fallback',stopped,lambda p:collision_loss(p,valid,stationary_box,bv))
    assert rows['stationary_heading_fallback']['after_descent'] > .9*rows['stationary_heading_fallback']['loss']
    curve=tensor([[[[2,0],[4,0],[5,1],[5,3],[4,5],[2,6]]]])
    turn_box=boxes.clone();turn_box[0,0,:,:2]=circles(curve,valid)[0][0,0,:,0]+tensor([.3,.3])
    turn_box[...,2:4]=.5
    check('turning_tail_sweep',curve,lambda p:collision_loss(p,valid,turn_box,bv))
    # Rotating all paths and actors about ego origin preserves collision loss.
    ang=.73; rot=tensor([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    rotated=boxes.clone();rotated[...,:2]=boxes[...,:2]@rot.T;rotated[...,4]+=ang
    error=abs((collision_loss(path@rot.T,valid,rotated,bv)-collision_loss(path,valid,boxes,bv)).item())
    assert error < (1e-9 if device=='cpu' else 1e-4)
    rows['rotation_invariance'] = dict(absolute_error=error)
    n=400; axis=-50+(np.arange(n)+.5)*.25
    mask=np.broadcast_to((np.abs(axis[:,None])<3),(n,n)).copy()
    sdf=tensor(make_sdf(mask,.25))[None]; known=torch.ones_like(sdf,dtype=torch.bool)
    for offset in [0.,2.5,4.5]:
        p=path.clone();p[...,1]=offset
        check(f'road_y_{offset}',p,lambda p:road_loss(p,valid,sdf,known),1,1,zero=offset==0)
    assert rows['road_y_4.5']['loss']>rows['road_y_2.5']['loss']
    p=path.clone();p[...,1]=4.5
    check('empty_map',p,lambda p:road_loss(p,valid,sdf,known*False),zero=True)
    hole=known.clone();hole[:,:,180:280]=False
    check('placeholder_patch',p,lambda p:road_loss(p,valid,sdf,hole),zero=True)
    p=path.clone();p[...,0]+=60;p[...,1]=4.5
    check('beyond_50m',p,lambda p:road_loss(p,valid,sdf,known),zero=True)
    p=path.clone();p[...,1]=4.5
    check('road_invalid_future',p,lambda p:road_loss(p,valid*False,sdf,known),zero=True)
    # Crossing a boundary must not zero out the remaining future losses.
    crossing=path.clone();crossing[...,1]=tensor([0,1,2,3.5,4.5,5.5])
    crossing.requires_grad_(True)
    cross_loss=road_loss(crossing,valid,sdf,known)
    cross_grad,=torch.autograd.grad(cross_loss,crossing)
    assert (cross_grad[0,0,3:,1]>0).all()
    rows['after_crossing']=dict(loss=cross_loss.item(),late_y_grad=cross_grad[0,0,3:,1].tolist())
    modes=path.repeat(1,6,1,1);modes[...,1]=tensor([0,1,2,3,4,5])[:,None]
    modes.requires_grad_(True)
    loss,best=imitation_loss(modes,path[:,0]+.1,valid)
    grad,=torch.autograd.grad(loss,modes)
    assert best.item()==0 and torch.count_nonzero(grad[:,1:])==0
    safe=collision_loss(modes,valid,boxes,bv)+road_loss(modes,valid,sdf,known)
    g,=torch.autograd.grad(safe,modes)
    assert (g.norm(dim=-1).sum(-1)>0).all()
    rows['six_modes']=dict(best_mode=best.item(),imitation_loss=loss.item(),
                          safety_grad_norm_per_mode=g.norm(dim=-1).sum(-1).tolist())
    mask_valid=valid.clone();mask_valid[:,3:]=False
    dirty=path.clone();dirty[:,:,3:]=float('nan');dirty.requires_grad_(True)
    l,_=imitation_loss(dirty,path[:,0]+.1,mask_valid);g,=torch.autograd.grad(l,dirty)
    assert torch.isfinite(l) and torch.isfinite(g).all() and torch.count_nonzero(g[:,:,3:])==0
    rows['masked_nan_imitation']=dict(loss=l.item(),invalid_gradient_max=g[:,:,3:].abs().max().item())
    gap=valid.clone();gap[:,2]=False
    dirty=path.clone().requires_grad_(True)
    l,_=imitation_loss(dirty,path[:,0]+.1,gap);g,=torch.autograd.grad(l,dirty)
    assert torch.count_nonzero(g[:,:,2:])==0
    rows['prefix_mask_gap']=dict(invalid_gradient_max=g[:,:,2:].abs().max().item())
    if device=='cpu':
        # Independent finite differences at non-tie locations, including yaw dependence.
        p=(path+tensor([.17,.31])).requires_grad_(True)
        assert torch.autograd.gradcheck(lambda p:collision_loss(p,valid,boxes,bv),(p,),eps=1e-6,atol=1e-5)
        p=(path+tensor([.17,4.31])).requires_grad_(True)
        assert torch.autograd.gradcheck(lambda p:road_loss(p,valid,sdf,known),(p,),eps=1e-6,atol=1e-5)
        rows['finite_difference_gradcheck']={'collision':True,'road':True}
    return rows


def pixel_centres(audit):
    """Independent image-space test using linear pixel-coordinate ramp images.

    Pillow actually resamples the ramps; compare recovered source coordinates
    mapped forward by the old and pixel-centre homographies, away from borders.
    """
    from PIL import Image
    y,x=np.mgrid[:900,:1600].astype(np.float32)
    ramps=[Image.fromarray(v) for v in [x,y]]
    rows=[]
    for sample in json.loads(Path(audit).read_text())['samples']:
        for cam in sample['cameras']:
            aug=cam['augmentation'];dims=tuple(aug['dimensions']);crop=tuple(aug['crop']);flip=aug['flip']
            values=[]
            for ramp in ramps:
                im=ramp.resize(dims).crop(crop)
                if flip:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                values.append(np.asarray(im))
            uv=np.stack(values,-1)
            yy,xx=np.mgrid[:256,:704]
            target=np.stack([xx,yy],-1)
            old=uv*aug['scale']-np.array(crop[:2])
            corrected=(uv+.5)*(np.array(dims)/[1600,900])-.5-np.array(crop[:2])
            if flip:
                old[...,0]=704-old[...,0];corrected[...,0]=703-corrected[...,0]
            good=(uv[...,0]>10)&(uv[...,0]<1590)&(uv[...,1]>10)&(uv[...,1]<890)
            olderr=float(np.abs(old[good]-target[good]).max())
            newerr=float(np.abs(corrected[good]-target[good]).max())
            assert newerr<.06 and olderr>newerr*5
            rows.append(dict(index=sample['index'],camera=cam['name'],old_max_pixel_error=olderr,
                             corrected_max_pixel_error=newerr))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--depth-audit',type=Path);a=p.parse_args()
    result={device:run(device) for device in ['cpu','cuda']}
    if a.depth_audit:result['pixel_centres']=pixel_centres(a.depth_audit)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
