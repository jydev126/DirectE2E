"""V4.1 geometry supervision. Model, assignment, controls and fusion remain V4."""
import torch
import torch.nn.functional as F
from .heads.navsim_v4_planner_head import (
    body_circles, GEOMETRY, vehicle_distance, gt20, relative_cost, global_mean,
    reconstruction, control_costs,
)
from .geometry import EXTENT, RESOLUTION, SHAPE


def pair_loss(z, y):
    # A negative binary target is missing. Neither end may be missing.
    pos = (y.unsqueeze(2) > y.unsqueeze(1)) & (y.unsqueeze(1) >= 0)
    count = pos.sum((1, 2))
    loss = F.softplus(z.unsqueeze(1) - z.unsqueeze(2)) * pos
    return global_mean((loss.sum((1, 2)) / count.clamp_min(1)).sum(), (count > 0).sum())


def road_distance(poses,labels):
    if tuple(labels['sdf'].shape[-2:]) != SHAPE:
        raise ValueError('V4.1 requires the 200 m SDF')
    left, right, bottom, top = EXTENT
    half = RESOLUTION / 2
    centers,_ = body_circles(poses[...,:2],GEOMETRY,poses[...,2])
    x,y = centers.unbind(-1)
    valid = ((x >= left+half) & (x <= right-half) & (y >= bottom+half) & (y <= top-half)
             & labels['has_valid_map'][:,None,None,None].bool())
    grid = torch.stack((2.*(x-left)/(right-left)-1.,2.*(y-bottom)/(top-bottom)-1.),-1)
    sdf = F.grid_sample(labels['sdf'][:,None].float(),grid.reshape(len(grid),-1,1,2),
                        align_corners=False,mode='bilinear',padding_mode='border')
    return sdf.reshape_as(x)-1.318203797,valid


@torch.no_grad()
def references(labels):
    target = labels['target'].float()
    road,valid = road_distance(gt20(target)[:,None],labels)
    col,hw,_ = vehicle_distance(target[:,None],labels)
    return road.masked_fill(~valid,torch.inf).amin(-1,keepdim=True),col.amin(-2,keepdim=True),hw


def potentials(layer,labels,ref):
    road,valid = road_distance(layer['traj_20'],labels)
    col,hw,good = vehicle_distance(layer['traj_8'],labels)
    cr = relative_cost(road,ref[0],.5)
    cc = relative_cost(col,ref[1],.4).amax(-2)
    ch = relative_cost(hw,ref[2],.5)
    return (global_mean((cr*valid).sum(),valid.sum(),1e-6),
            (cc*good).sum(-1).mean()+.5*(ch*good).sum(-1).mean())


@torch.no_grad()
def geometric_targets(layer,labels,ego):
    road,valid = road_distance(layer['traj_20'].detach(),labels)
    col,hw,good = vehicle_distance(layer['traj_8'].detach(),labels,True)
    # -1 means unobserved, never a safe/unsafe training example.
    yr = (~((road<0)&valid).any((2,3))).float().masked_fill(~valid.any((2,3)), -1.)
    yc = ~((col<0)&good.unsqueeze(-2)).any((2,3,4))
    yh = yc & ((ego[:,:1].clamp_min(0)<.5) | ~((hw<0)&good).any((2,3)))
    return torch.stack([yr,yc,yh],-1).float()


def generation_losses(pred,labels):
    ref = references(labels)
    terms = []
    for w,l in zip((.2,.4,1.),pred['layers']):
        road,veh = potentials(l,labels,ref)
        terms.append(w*torch.stack([road,veh,control_costs(l)[0]]))
    road,veh,smooth = (sum(terms)/1.6).unbind()
    return dict(rec=reconstruction(pred,labels),road=road,veh=veh,smooth=smooth)


def scorer_loss(pred,labels,ego):
    last = pred['layers'][-1]
    y = geometric_targets(last,labels,ego)
    z,im = pred['z_safe'].float(),pred['z_im'].float()
    terms = F.binary_cross_entropy_with_logits(z,y.clamp_min(0),reduction='none')
    bce = terms.masked_fill(y<0,0.).sum(-1).mean()
    pair = sum(pair_loss(z[...,i],y[...,i]) for i in range(3))/3.
    ade = (last['traj_8'].detach()[...,:2]-labels['target'][:,None,:,:2]).norm(dim=-1).mean(-1)
    imit = -((-ade.square()/(2.*.5**2)).softmax(-1)*im.log_softmax(-1)).sum(-1).mean()
    suppress = (-torch.log(1.-im.softmax(-1)+1e-6)*(y[...,:2]==0).any(-1)).mean()
    return bce+.5*pair+imit+.25*suppress

