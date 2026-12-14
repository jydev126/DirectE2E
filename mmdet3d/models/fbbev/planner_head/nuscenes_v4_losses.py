"""V4 fine-tuning with nuScenes' 3 s labels, 72 m SDF and vehicle footprint."""
import torch
from torch.nn import functional as F

from .mmp_geometry import RADIUS, body_circles
from .navsim_v4_planner_head import control_costs, reconstruction
from .physical_potential_losses import box_distance, global_mean, pair_loss, relative_cost, velocity


def road(poses, y):
    centers, _ = body_circles(poses[..., :2], path_heading=poses[..., 2])
    x, z = centers.unbind(-1)
    mask = ((x >= -19.875) & (x <= 51.875) & (z >= -35.875) & (z <= 35.875)
            & y['has_valid_map'][:, None, None, None].bool())
    grid = (centers - centers.new_tensor([-20., -36.])) / 36. - 1.
    d = F.grid_sample(y['sdf'][:,None].float(), grid.reshape(len(grid), -1, 1, 2),
                      align_corners=False, mode='bilinear', padding_mode='border')
    return d.reshape_as(x) - RADIUS, mask


def vehicles(poses, y, evaluation=False):
    centers, _ = body_circles(poses[..., :2], path_heading=poses[..., 2])
    boxes = y['future_boxes'].float().transpose(1, 2)[:, None]
    valid = (y['future_valid'].bool().transpose(1, 2)[:, None] & torch.isfinite(boxes).all(-1)
             & (boxes[..., 2:4] > 0).all(-1))
    boxes = torch.where(valid[..., None], boxes, 0.)
    v = velocity(poses)
    speed = v.norm(dim=-1, keepdim=True)
    shift = torch.where(speed < .5, 0., v*.8) if evaluation else v*(6./speed.clamp_min(12.))
    col = box_distance(centers.unsqueeze(-2), boxes.unsqueeze(-3), radius=RADIUS)
    hw = box_distance((centers[..., -1, :] + shift).unsqueeze(-2), boxes, radius=RADIUS)
    return col, hw, valid


@torch.no_grad()
def references(y):
    # Converter GT is a displacement of the LiDAR centre. Undo the rotating lever
    # arm for the road/vehicle footprint, which is anchored at the ego origin.
    target = y['target'].float()
    h = target[..., 2]
    c, s = h.cos()-1., h.sin()
    x, z = y['offset'].unbind(-1)
    delta = torch.stack((c*x[:,None]-s*z[:,None], s*x[:,None]+c*z[:,None]), -1)
    p = torch.cat((target[...,:2]-delta, h[...,None]), -1)
    # Match V4's 5 Hz road samples, only up to 3 seconds.
    path = torch.cat((torch.zeros_like(p[:,:1]), p), 1)
    t = torch.arange(1,16, device=p.device)*2
    j = (t//5).clamp_max(5)
    fine = torch.lerp(path[:,j], path[:,j+1], ((t-j*5).float()/5.)[None,:,None])
    d, valid = road(fine[:,None], y)
    col, hw, _ = vehicles(p[:,None], y)
    return d.masked_fill(~valid, torch.inf).amin(-1, keepdim=True), col.amin(-2, keepdim=True), hw


@torch.no_grad()
def targets(layer, y, ego):
    d, valid = road(layer['traj_20'][:,:,:15], y)
    col, hw, good = vehicles(layer['traj_8'][:,:,:6], y, True)
    yr = ~((d<0) & valid).any((2,3))
    yc = ~((col<0) & good.unsqueeze(-2)).any((2,3,4))
    yh = yc & ((ego[:,:1] < .5) | ~((hw<0) & good).any((2,3)))
    return torch.stack((yr,yc,yh), -1).float()


def losses(pred, y, ego, to_sensor):
    assert y['fut_valid'].all()
    ref = references(y)
    terms, converted = [], []
    for w, layer in zip((.2,.4,1.),pred['layers']):
        pose = layer['traj_8'][:,:,:6]
        d, valid = road(layer['traj_20'][:,:,:15], y)
        col, hw, good = vehicles(pose, y)
        cr = relative_cost(d,ref[0],.5)
        cc = relative_cost(col,ref[1],.4).amax(-2)
        ch = relative_cost(hw,ref[2],.5)
        lr = global_mean((cr*valid).sum(),valid.sum(),1e-6)
        lv = (cc*good).sum(-1).mean()+.5*(ch*good).sum(-1).mean()
        terms.append(w*torch.stack([lr,lv,control_costs(layer)[0]]))
        xy = to_sensor(pose,y['offset'])
        converted.append(dict(traj=xy, heading=layer['heading'][:,:,:6],
                              disp=torch.diff(xy,dim=2,prepend=torch.zeros_like(xy[:,:,:1]))))
    lr, lv, smooth = (sum(terms)/1.6).unbind()
    init = to_sensor(pred['traj_8_init'][:,:,:6], y['offset'])
    rec = reconstruction(dict(traj_8_init=init, layers=converted), y)
    labels = targets(pred['layers'][-1], y, ego)
    z, im = pred['z_safe'].float(), pred['z_im'].float()
    bce = F.binary_cross_entropy_with_logits(z,labels,reduction='none').sum(-1).mean()
    pair = sum(pair_loss(z[...,i],labels[...,i]) for i in range(3))/3.
    ade = (xy.detach()-y['target'][:,None,:,:2]).norm(dim=-1).mean(-1)
    imit = -((-ade.square()/(2.*.5**2)).softmax(-1)*im.log_softmax(-1)).sum(-1).mean()
    suppress = (-torch.log(1.-im.softmax(-1)+1e-6)*(labels[...,:2]==0).any(-1)).mean()
    return dict(rec=rec, road=lr, veh=lv, smooth=smooth, scorer=bce+.5*pair+imit+.25*suppress)
