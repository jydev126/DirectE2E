"""Training-only parallel CenterPoint and four-channel BEV segmentation heads."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class NavsimAuxHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv(256, 128)
        self.branches = nn.ModuleDict({name: nn.Conv2d(128, n, 1) for name, n in
                                      [('heatmap', 4), ('offset', 2), ('height_z', 1), ('dim', 3), ('rot', 2), ('vel', 2)]})
        nn.init.constant_(self.branches['heatmap'].bias, -2.19)
        self.seg = nn.Sequential(conv(256, 128), conv(128, 64), nn.Conv2d(64, 4, 1))

    def forward(self, bev):
        stem = self.stem(bev)
        return dict(det={name: branch(stem) for name, branch in self.branches.items()}, seg=self.seg(bev))

    @staticmethod
    def losses(output, labels):
        det, logits = output['det'], output['seg']
        boxes, valid = labels['det_boxes'], labels['det_valid_mask'].bool()
        centers = (boxes[..., :2]-boxes.new_tensor([-16., -32.]))/.5
        indices = centers.floor().long().clamp(0, 127)
        heatmap = torch.zeros_like(det['heatmap'])
        # CenterNet radius at minimum overlap .7, evaluated on padded 48 boxes.
        h, w = boxes[..., 4]/.5, boxes[..., 3]/.5
        r1 = (h+w+((h+w)**2-4*w*h*.3/1.7).clamp_min(0).sqrt())/2
        r2 = (2*(h+w)+(4*(h+w)**2-16*.3*w*h).clamp_min(0).sqrt())/2
        r3 = (-1.4*(h+w)+(1.96*(h+w)**2+16*.7*.3*w*h).clamp_min(0).sqrt())/2
        radius = torch.minimum(torch.minimum(r1, r2), r3).floor().clamp_min(0).long()
        for b, j in valid.nonzero().tolist():
            x, y = indices[b, j].tolist(); r = int(radius[b, j])
            ys = torch.arange(max(0, y-r), min(128, y+r+1), device=boxes.device)
            xs = torch.arange(max(0, x-r), min(128, x+r+1), device=boxes.device)
            gaussian = torch.exp(-((ys[:, None]-y)**2+(xs[None]-x)**2)/(2*((2*r+1)/6)**2))
            patch = heatmap[b, int(boxes[b, j, 9]), ys[:, None], xs[None]]
            heatmap[b, int(boxes[b, j, 9]), ys[:, None], xs[None]] = torch.maximum(patch, gaussian)
        p = det['heatmap'].sigmoid().clamp(1e-5, 1-1e-5)
        positive = heatmap.eq(1)
        hm = -(torch.where(positive, (1-p)**2*p.log(), (1-heatmap)**4*p**2*(1-p).log())).sum()/positive.sum().clamp_min(1)
        targets = dict(offset=centers-indices, height_z=boxes[..., 2:3],
                       dim=boxes[..., 3:6].clamp_min(1e-4).log(),
                       rot=torch.stack((boxes[..., 6].sin(), boxes[..., 6].cos()), -1), vel=boxes[..., 7:9])
        regression = {}
        index = indices[..., 1]*128+indices[..., 0]
        for name, target in targets.items():
            value = det[name].flatten(2).gather(2, index[:, None].expand(-1, target.size(-1), -1)).transpose(1, 2)
            loss = F.smooth_l1_loss(value, target, reduction='none').mean(-1)
            regression[name] = (loss*valid).sum()/valid.sum().clamp_min(1)
        packed = labels['semantics'].long()
        target = torch.stack([((packed >> c) & 1).to(logits) for c in range(4)], 1)
        mask = torch.cat((labels['has_valid_map'][:, None].expand(-1, 3), torch.ones_like(labels['has_valid_map'][:, None])), 1).to(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean((2, 3))
        prob = logits.sigmoid()
        dice = 1-(2*(prob*target).sum((2, 3))+1)/(prob.sum((2, 3))+target.sum((2, 3))+1)
        seg = ((bce+dice)*mask).sum()/mask.sum().clamp_min(1)
        return dict(det=hm+.25*sum(regression.values()), seg=seg, hm=hm, **regression)
