"""Rear-axle bicycle model. The same FP32 integrator is used for anchors and decoding."""
import math

import torch
from torch import nn


def latent(controls):
    a, u = controls.float().unbind(-1)
    return torch.atanh(torch.stack(((a+.5)/4.5, u), -1).clamp(-.98, .98))


def curvature_limit(v):
    return (4.5 / (v.square()+1.)).clamp_max(.185)


def wrap(angle):
    return torch.remainder(angle+math.pi, 2*math.pi)-math.pi


class KinematicBicycle(nn.Module):
    def __init__(self):
        super().__init__()
        # Interpolate a piecewise-linear control at 0.05, 0.15, ... 3.95 s.
        w = torch.zeros(40, 8)
        for step in range(40):
            idx = max(0., (step+.5)/5.-1.)
            j = int(idx)
            w[step,j] = 1.-(idx-j)
            w[step,min(j+1,7)] += idx-j
        self.register_buffer('W_interp', w)

    def forward(self, z, vx):
        # Preserve open bounds even when tanh rounds to +/-1 in float32.
        bound = 1.-torch.finfo(torch.float32).eps
        za,u = z.float().tanh().clamp(-bound,bound).unbind(-1)
        a = -.5+4.5*za
        a40 = torch.einsum('st,bkt->bks',self.W_interp,a)
        u40 = torch.einsum('st,bkt->bks',self.W_interp,u)
        # Only velocity depends nonlinearly on the previous state. The remaining
        # RK2 recurrences can use exact prefix sums of their per-step increments.
        v = vx.float().reshape(-1,1).clamp_min(0).expand_as(a[...,0])
        velocities = [v]
        for acc in a40.unbind(-1):
            v = torch.relu(v + .1*acc)
            velocities.append(v)
        vs = torch.stack(velocities,-1)
        vm = .5*(vs[...,1:]+vs[...,:-1])
        kappa = u40*curvature_limit(vm)
        rate = vm*kappa
        yaw = (.1*rate).cumsum(-1)
        mid = yaw-.05*rate
        x = (.1*vm*mid.cos()).cumsum(-1)
        y = (.1*vm*mid.sin()).cumsum(-1)
        full = torch.stack((x,y,yaw),-1)
        xy = full[:,:,4::5,:2]
        heading = wrap(yaw[...,4::5])
        poses = torch.cat((xy,heading.unsqueeze(-1)),-1)
        vk = vs[...,5::5]
        kk = u*curvature_limit(vk)
        return dict(traj_40=full,traj_20=full[:,:,1::2],traj_8=poses,
                    v=vs[...,1:],kappa=kappa,yaw_rate=rate,
                    a_knots=a,u_knots=u,kappa_knots=kk,yaw_rate_knots=vk*kk,
                    poses=poses,traj=xy,heading=torch.stack((heading.sin(),heading.cos()),-1),
                    disp=torch.diff(xy,dim=2,prepend=torch.zeros_like(xy[:,:,:1])),z=z)

