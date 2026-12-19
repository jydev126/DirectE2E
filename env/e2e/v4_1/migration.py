"""Historical inputs used exclusively to import frozen arrays and measure the repair."""
import torch
import torch.nn.functional as F
from .heads.navsim_v4_planner_head import body_circles, GEOMETRY

SOURCE = dict(cache='work_dirs/navsim/v2a/cache', road_cache='work_dirs/navsim/road_sdf_v4_76m',
              index='work_dirs/navsim/navtrain.sqlite',
              manifests='work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3')


def road_distance(poses,labels):
    centers,_ = body_circles(poses[...,:2],GEOMETRY,poses[...,2])
    x,y = centers.unbind(-1)
    valid = ((x>=-19.875)&(x<=75.875)&(y>=-35.875)&(y<=35.875)
             & labels['has_valid_map'][:,None,None,None].bool())
    grid = torch.stack((2.*(x+20.)/96.-1.,2.*(y+36.)/72.-1.),-1)
    sdf = F.grid_sample(labels['sdf'][:,None].float(),grid.reshape(len(grid),-1,1,2),
                        align_corners=False,mode='bilinear',padding_mode='border')
    return sdf.reshape_as(x)-1.318203797,valid
