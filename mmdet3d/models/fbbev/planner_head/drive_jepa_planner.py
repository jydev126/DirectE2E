"""Fixed 32-proposal visual planner. Forward accepts only BEV and command."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from mmdet.models import HEADS
from .mmp_geometry import headings, prefix_valid, sample_bev, safety_geometry


def mlp(nin, hidden, nout):
    return nn.Sequential(nn.Linear(nin, hidden), nn.ReLU(), nn.Linear(hidden, nout))


class ProposalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Linear(256, 64)
        self.step = nn.Sequential(nn.Linear(576, 128), nn.LayerNorm(128), nn.ReLU())
        self.path = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.ReLU())
        self.qnorm, self.enorm = nn.LayerNorm(256), nn.LayerNorm(256)
        self.gate = nn.Linear(512, 256)
        self.attn_norm = nn.LayerNorm(256)
        self.attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.ffn_norm = nn.LayerNorm(256)
        self.ffn = mlp(256, 1024, 256)
        self.reg = mlp(256, 256, 12)
        # Start with the actual clustered anchors, retaining gradients for refinement.
        nn.init.zeros_(self.reg[-1].weight)
        nn.init.zeros_(self.reg[-1].bias)
        self.register_buffer('template', torch.tensor([[x, y] for x in [-1.5, 0., 2.]
                                                      for y in [-1.5, 0., 1.5]]))

    def forward(self, bev, q, disp):
        traj = disp.cumsum(2)
        yaw = headings(traj)
        x, y = self.template[:, 0], self.template[:, 1]
        offsets = torch.stack((yaw.cos()[..., None]*x-yaw.sin()[..., None]*y,
                               yaw.sin()[..., None]*x+yaw.cos()[..., None]*y), -1)
        features = sample_bev(bev, traj[..., None, :]+offsets)
        e = self.path(self.step(self.point(features).flatten(-2)).flatten(-2))
        qn, en = self.qnorm(q), self.enorm(e)
        q = q+torch.sigmoid(self.gate(torch.cat((qn, en), -1)))*en
        qn = self.attn_norm(q)
        q = q+self.attn(qn, qn, qn, need_weights=False)[0]
        q = q+self.ffn(self.ffn_norm(q))
        disp = disp+self.reg(q).reshape(-1, 32, 6, 2)
        return q, disp


@HEADS.register_module()
class DriveJepaStylePlannerHead(nn.Module):
    def __init__(self, anchors_path):
        super().__init__()
        anchors = torch.from_numpy(np.load(anchors_path)).float()
        assert anchors.shape == (32, 6, 2) and torch.isfinite(anchors).all()
        self.register_buffer('anchors_32_disp', anchors)
        self.anchor_mlp = mlp(12, 256, 256)
        self.proposals = nn.Embedding(32, 256)
        self.layers = nn.ModuleList([ProposalLayer(), ProposalLayer()])
        self.safe_norm = nn.LayerNorm(256)
        self.safe = mlp(256, 128, 2)
        self.cmd_emb = nn.Embedding(4, 256)
        self.qnorm, self.cnorm = nn.LayerNorm(256), nn.LayerNorm(256)
        self.cmd_gate = nn.Linear(512, 256)
        self.im = mlp(256, 128, 1)

    def forward(self, F_bev, command):
        assert command.ndim == 1 and ((command >= 0) & (command <= 2)).all()
        b = len(F_bev)
        q = self.anchor_mlp(self.anchors_32_disp.cumsum(1).flatten(1))+self.proposals.weight
        q = q[None].expand(b, -1, -1)
        disp = self.anchors_32_disp[None].expand(b, -1, -1, -1)
        layers = []
        for layer in self.layers:
            q, disp = layer(F_bev, q, disp)
            layers.append(dict(disp=disp, traj=disp.cumsum(2)))
        safe = self.safe(self.safe_norm(q))
        if self.training:
            command = torch.where(torch.rand(b, device=command.device) < .4, 3, command)
        qn = self.qnorm(q)
        cn = self.cnorm(self.cmd_emb(command.long()))[:, None].expand(-1, 32, -1)
        h = qn+torch.sigmoid(self.cmd_gate(torch.cat((qn, cn), -1)))*cn
        im = self.im(h).squeeze(-1)
        score = F.log_softmax(im, -1)+torch.log(safe.sigmoid()+1e-6).sum(-1)
        best = score.argmax(-1)
        return dict(layers=layers, safety_logits=safe, im_logits=im, score=score,
                    selected=layers[-1]['traj'][torch.arange(b, device=best.device), best])

    def loss(self, pred, gt, valid, pseudo, pseudo_valid, boxes, box_valid, sdf, has_map, sample_weight):
        valid = prefix_valid(valid)
        gt = torch.where(valid[..., None], gt, torch.zeros_like(gt))
        dgt = torch.diff(gt, dim=1, prepend=torch.zeros_like(gt[:, :1]))
        weight = valid[:, None, :, None]
        denominator = (valid.sum(-1)*2).clamp_min(1)
        batch = torch.arange(len(gt), device=gt.device)
        reg, distill = gt.new_zeros(len(gt)), gt.new_zeros(len(gt))
        for scale, layer in zip([.5, 1.], pred['layers']):
            traj = torch.where(weight, layer['traj'], 0)
            disp = torch.where(weight, layer['disp'], 0)
            distance = ((traj-gt[:, None]).abs()*weight).sum((2, 3))/denominator[:, None]
            best = distance.detach().argmin(-1)
            reg = reg+scale*((disp-dgt[:, None]).abs()*weight).sum((2, 3))[batch, best]/denominator
            reg = reg+scale*.5*distance[batch, best]
            for i in range(len(gt)):
                targets = pseudo[i, pseudo_valid[i].bool()]
                if not len(targets) or not valid[i].any():
                    continue
                available = torch.arange(32, device=gt.device)
                available = available[available != best[i]]
                cost = ((traj[i, available, None]-targets[None]).abs()*valid[i, None, None, :, None]).sum((-1, -2))/denominator[i]
                rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
                distill[i] = distill[i]+scale*cost[rows, cols].mean()
        cls = F.cross_entropy(pred['im_logits'], best, reduction='none')*valid.any(-1)
        geo = safety_geometry(pred['layers'][-1]['traj'], valid, boxes, box_valid, sdf, has_map,
                              exempt_stopped=False)
        targets = torch.stack((geo['nc'], geo['dac']), -1).detach().to(gt)
        smask = torch.stack((geo['nc_valid'], geo['dac_valid']), -1)
        safety = F.binary_cross_entropy_with_logits(pred['safety_logits'], targets, reduction='none')
        safety = torch.where(smask, safety, 0).sum((1, 2))/smask.sum((1, 2)).clamp_min(1)
        values = dict(im_reg=5*reg, im_cls=cls, distill=1.5*distill,
                      coll=2*geo['coll'], road=geo['road'], safety_cls=safety)
        return {'loss_'+k: (v*sample_weight).mean() for k, v in values.items()}
