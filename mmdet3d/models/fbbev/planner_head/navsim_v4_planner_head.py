"""V4 control refinement, geometry-only supervision, and command-isolated ranking."""
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .kinematic_bicycle import KinematicBicycle, latent, wrap
from .mmp_geometry import sample_bev, body_circles
from .navsim_v3_planner_head import PhysicalScorer, progress
from .navsim_losses import GEOMETRY
from .physical_potential_losses import (chomp, box_distance, global_mean, relative_cost,
                                         pair_loss, velocity)


class ControlLayer(nn.Module):
    """Reuse V3 attention and fusion. Sample the current integrated trajectory."""
    def __init__(self, base, offsets):
        super().__init__()
        for name in ('local_reduce','local_embed','cross','cross_q_norm','cross_kv_norm',
                     'norms','gates','self_norm','self_attn','ffn_norm','ffn'):
            setattr(self,name,getattr(base,name))
        self.register_buffer('base_offsets',offsets.clone())
        self.offset = nn.Linear(256,8*9*2)
        self.weights = nn.Linear(256,8*9)
        self.control = nn.Linear(256,16)
        for layer in (self.offset,self.control):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,q,poses,bev,glob,ego):
        b,k = q.shape[:2]
        offsets = self.offset(q).reshape(b,k,8,9,2).tanh()*q.new_tensor([3.,2.])
        dx,dy = (offsets+self.base_offsets).unbind(-1)
        yaw = poses[...,2,None]
        c,s = yaw.cos(),yaw.sin()
        grid = poses[...,None,:2]+torch.stack([dx*c-dy*s,dx*s+dy*c],-1)
        weights = self.weights(q).reshape(b,k,8,9).softmax(-1)
        local = (sample_bev(bev,grid)*weights[...,None]).sum(-2)
        local = self.local_embed(self.local_reduce(local).flatten(2))
        context = self.cross_kv_norm(glob)
        scene = self.cross(self.cross_q_norm(q),context,context,need_weights=False)[0]
        q = self.norms[0](q)
        for norm,gate,value in zip(self.norms[1:],self.gates,(local,scene,ego[:,None])):
            value = norm(value)
            q = q + gate(value).sigmoid()*value
        h = self.self_norm(q)
        q = q+self.self_attn(h,h,h,need_weights=False)[0]
        q = q+self.ffn(self.ffn_norm(q))
        return q,self.control(q).reshape(b,k,8,2)


def control_costs(layer):
    jerk = torch.diff(layer['a_knots'],dim=-1)/.5
    dk = torch.diff(layer['kappa_knots'],dim=-1)/.5
    excess = F.relu(jerk.abs()-4.).square()+F.relu(dk.abs()-.15).square()
    smooth = (excess+.05*jerk.square()+.5*dk.square()).mean()
    smooth = smooth+F.relu(layer['yaw_rate_knots'].abs()-.8).square().mean()
    return smooth,excess.mean(-1)


@torch.no_grad()
def energy(layer,safe,im,alpha_road=1.5,alpha_col=1.5,alpha_hw=.5,w_im=.1,w_prog=0.,w_jerk=.02):
    road,col,hw = F.logsigmoid(safe.float()).unbind(-1)
    penalty = control_costs(layer)[1]
    fixed = alpha_road*road+alpha_col*col+alpha_hw*hw-w_jerk*penalty
    log_im = im.float().log_softmax(-1)
    prog = progress(layer['traj_8'],im)
    score = fixed+w_im*log_im+w_prog*prog
    return dict(fixed=fixed,log_im=log_im,progress=prog,jerk_norm=penalty,
                score=score,selected=score.argmax(-1))


class V4PlannerHead(nn.Module):
    def __init__(self,generator,controls,energy_cfg,use_truncated_diffusion=False):
        super().__init__()
        if use_truncated_diffusion:
            raise NotImplementedError('V4 has deterministic controls only')
        assert controls.shape==(64,8,2) and torch.isfinite(controls).all()
        self.register_buffer('z0',latent(controls))
        self.bike = KinematicBicycle()
        self.scorer = PhysicalScorer()
        for name in ('anchor_embed','proposals','ego_embed','global_downsample','global_position'):
            setattr(self,name,getattr(generator,name))
        self.layers = nn.ModuleList(ControlLayer(layer,self.scorer.offsets) for layer in generator.layers)
        assert len(self.layers)==3
        self.energy_cfg = energy_cfg

    def generate(self,bev,ego,permutation):
        # Noise/dropout for the conditioning branch only. Integration always uses measured vx.
        vx = ego[:,0]
        dropped = torch.zeros_like(ego[:,:1])
        if self.training:
            dropped = (torch.rand_like(dropped)<.4).to(ego)
            ego = (ego+torch.randn_like(ego)*ego.new_tensor([.2,.2,.15,.15]))*(1.-dropped)
        embedded = self.ego_embed(torch.cat((ego,dropped),-1))
        glob = self.global_downsample(bev).flatten(2).transpose(1,2)
        glob = glob+self.global_position(self.scorer.coords)[None]
        z,proposal = self.z0,self.proposals.weight
        if permutation is not None:
            z,proposal = z[permutation],proposal[permutation]
        z = z[None].expand(len(bev),-1,-1,-1)
        init = self.bike(z,vx)['traj_8']
        q = self.anchor_embed(init[...,:2].flatten(2))+proposal[None]
        poses = init
        layers = []
        for layer in self.layers:
            q,dz = layer(q,poses,bev,glob,embedded)
            z = z+dz
            result = self.bike(z,vx)
            poses = result['traj_8']
            layers.append(result)
        return init,layers

    def forward(self,bev,ego_status,command,permutation=None):
        init,layers = self.generate(bev,ego_status,permutation)
        poses = layers[-1]['traj_8']
        safe,im = self.scorer(bev,poses.detach(),ego_status,command)
        choice = energy(layers[-1],safe,im,**self.energy_cfg)
        selected = poses[torch.arange(len(bev),device=bev.device),choice['selected']]
        return dict(layers=layers,traj_8_init=init,poses=selected,z_safe=safe,z_im=im,**choice)


def gt20(target):
    xy = torch.cat([torch.zeros_like(target[:,:1,:2]),target[...,:2]],1)
    h = target[...,2]
    yaw = wrap(torch.diff(h,dim=1,prepend=torch.zeros_like(h[:,:1]))).cumsum(1)
    a = torch.cat([xy,F.pad(yaw,(1,0))[...,None]],-1)
    # 0.2/0.5 = 2/5; form integer numerators to avoid knot roundoff.
    t = torch.arange(1,21,device=target.device)*2
    lo = (t//5).clamp_max(7)
    return torch.lerp(a[:,lo],a[:,lo+1],((t-lo*5).float()/5.)[None,:,None])


def road_distance(poses,labels):
    centers,_ = body_circles(poses[...,:2],GEOMETRY,poses[...,2])
    x,y = centers.unbind(-1)
    valid = ((x>=-19.875)&(x<=75.875)&(y>=-35.875)&(y<=35.875)
             & labels['has_valid_map'][:,None,None,None].bool())
    grid = torch.stack((2.*(x+20.)/96.-1.,2.*(y+36.)/72.-1.),-1)
    sdf = F.grid_sample(labels['sdf'][:,None].float(),grid.reshape(len(grid),-1,1,2),
                        align_corners=False,mode='bilinear',padding_mode='border')
    return sdf.reshape_as(x)-1.318203797,valid


def vehicle_distance(poses,labels,evaluation=False):
    centers,_ = body_circles(poses[...,:2],GEOMETRY,poses[...,2])
    boxes = labels['future_boxes'].float().transpose(1,2)[:,None]
    good = (labels['future_valid'].bool().transpose(1,2)[:,None] & torch.isfinite(boxes).all(-1)
            & (boxes[...,2:4]>0).all(-1))
    boxes = torch.where(good[...,None],boxes,0.)
    v = velocity(poses)
    speed = v.norm(dim=-1,keepdim=True)
    shift = torch.where(speed<.5,0.,v*.8) if evaluation else v*(6./speed.clamp_min(12.))
    col = box_distance(centers.unsqueeze(-2),boxes.unsqueeze(-3))
    hw = box_distance((centers[...,-1,:]+shift).unsqueeze(-2),boxes)
    return col,hw,good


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
    yr = ~((road<0)&valid).any((2,3))
    yc = ~((col<0)&good.unsqueeze(-2)).any((2,3,4))
    yh = yc & ((ego[:,:1].clamp_min(0)<.5) | ~((hw<0)&good).any((2,3)))
    return torch.stack([yr,yc,yh],-1).float()


@torch.no_grad()
def match(initial,labels):
    xy = initial[...,:2]
    gt = labels['target'][:,None,:,:2]
    winner = (xy-gt).norm(dim=-1).mean(-1).argmin(-1)
    # One assignment for all three layers, including the pseudo-label exclusion.
    cost = (xy[:,:,None]-labels['pseudo'][:,None]).abs().mean((3,4))
    cost[torch.arange(len(winner),device=winner.device),winner] = 1e9
    target = torch.zeros_like(labels['pseudo'],dtype=torch.long)[...,0,0].cpu()
    valid = labels['pseudo_valid'].cpu().bool()
    for b,mat in enumerate(cost.cpu().numpy()):
        active = valid[b].nonzero().flatten()
        if active.numel():
            row,col = linear_sum_assignment(mat[:,active.numpy()])
            target[b,active[col]] = torch.from_numpy(row)
    return winner,target.to(xy.device)


def reconstruction(pred,labels):
    gt = labels['target'].float()
    xy = gt[...,:2]
    disp = torch.diff(xy,dim=1,prepend=torch.zeros_like(xy[:,:1]))
    head = torch.stack([gt[...,2].sin(),gt[...,2].cos()],-1)
    winner,pseudo = match(pred['traj_8_init'],labels)
    row = torch.arange(len(gt),device=gt.device)
    total = gt.new_zeros(len(gt))
    for weight,l in zip((.25,.5,1.),pred['layers']):
        loss = ((l['disp'][row,winner]-disp).abs().mean((1,2))
                + .5*(l['traj'][row,winner]-xy).abs().mean((1,2))
                + .5*F.smooth_l1_loss(l['heading'][row,winner],head,reduction='none').mean((1,2)))
        error = (l['traj'][row[:,None],pseudo]-labels['pseudo']).abs().mean((2,3))
        total = total+weight*(5.*loss+1.5*(error*labels['pseudo_valid']).sum(1))
    return (total*labels['sample_weight']).mean()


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
    bce = F.binary_cross_entropy_with_logits(z,y,reduction='none').sum(-1).mean()
    pair = sum(pair_loss(z[...,i],y[...,i]) for i in range(3))/3.
    ade = (last['traj_8'].detach()[...,:2]-labels['target'][:,None,:,:2]).norm(dim=-1).mean(-1)
    imit = -((-ade.square()/(2.*.5**2)).softmax(-1)*im.log_softmax(-1)).sum(-1).mean()
    suppress = (-torch.log(1.-im.softmax(-1)+1e-6)*(y[...,:2]==0).any(-1)).mean()
    return bce+.5*pair+imit+.25*suppress

