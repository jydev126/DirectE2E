"""Isolated FB-BEV model: no ego state, timestamps, or pose-driven history."""
import torch
from torch import nn
from mmdet.models import DETECTORS
from .bev_planner import BEVPlanner
from ..view_transformation.fb_mmp_projection import DepthAwareBackwardProjection


@DETECTORS.register_module()
class BEVPlannerFBMMP(BEVPlanner):
    def __init__(self, **kwargs):
        assert kwargs['align_prev_bev'] is False
        assert kwargs.get('with_ego_status', False) is False
        assert all(kwargs.get(k) is None for k in ['occupancy_head', 'map_head', 'pts_bbox_head', 'motion_head', 'img_det_2d_head'])
        # History is directly concatenated: no relative age or transform channel.
        kwargs['fuse_history_bev'] = False
        super().__init__(**kwargs)
        self.backward_projection = DepthAwareBackwardProjection()
        self.history_fusion = nn.Sequential(nn.Conv2d(400, 80, 1, bias=False), nn.BatchNorm2d(80), nn.ReLU())
        self.coordinates = nn.Sequential(nn.Conv2d(258, 256, 3, padding=1, bias=False),
                                        nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 256, 1))
        y, x = torch.meshgrid((torch.arange(128)+.5)/128*2-1,
                              (torch.arange(128)+.5)/128*2-1, indexing='ij')
        self.register_buffer('xy', torch.stack((x, y), 0)[None])
        self.history_bev = None

    def extract_img_bev_feat(self, img, img_metas, **kwargs):
        context, _ = self.image_encoder(img[0])
        params = img[1:7]
        context, depth = self.depth_net(context, self.depth_net.get_mlp_input(*params))
        current = self.forward_projection(params, context, depth)
        current = current+self.backward_projection(context, depth, params)
        starts = torch.tensor([m['start_of_sequence'] for m in img_metas], device=current.device)
        if self.history_bev is None or self.history_bev.shape[0] != len(current):
            self.history_bev = current.detach().repeat(1, 4, 1, 1)
        history = torch.where(starts[:, None, None, None], current.detach().repeat(1, 4, 1, 1), self.history_bev)
        frames = torch.cat((current, history), 1)
        self.history_bev = frames[:, :320].detach().clone()
        bev = self.bev_encoder(self.history_fusion(frames))[0]
        bev = self.coordinates(torch.cat((bev, self.xy.expand(len(bev), -1, -1, -1)), 1))
        return dict(img_bev_feat=[bev], depth=depth, context=context, cam_params=params)

    def forward_train(self, img_inputs, img_metas, gt_depth, mmp_command, mmp_gt,
                      mmp_valid, mmp_pseudo, mmp_pseudo_valid, mmp_boxes,
                      mmp_box_valid, mmp_sdf, mmp_has_map, mmp_sample_weight, **kwargs):
        result = self.extract_img_bev_feat(img_inputs, img_metas)
        pred = self.planner_head(result['img_bev_feat'][0], mmp_command)
        losses = self.planner_head.loss(pred, mmp_gt, mmp_valid, mmp_pseudo, mmp_pseudo_valid,
                                       mmp_boxes, mmp_box_valid, mmp_sdf, mmp_has_map, mmp_sample_weight)
        losses.update(self.depth_net.get_depth_loss(gt_depth, result['depth']))
        with torch.no_grad():
            valid = mmp_valid.bool().long().cumprod(-1).bool()
            delta = torch.diff(pred['selected'], dim=1, prepend=torch.zeros_like(pred['selected'][:, :1]))
            dgt = torch.diff(mmp_gt, dim=1, prepend=torch.zeros_like(mmp_gt[:, :1]))
            losses['pred_distance'] = (delta.norm(dim=-1)*valid).sum(-1).mean()
            losses['gt_distance'] = (dgt.norm(dim=-1)*valid).sum(-1).mean()
        return losses

    def forward_test(self, img_inputs, img_metas, mmp_command, **kwargs):
        return self.simple_test(img_metas, img_inputs, mmp_command)

    def simple_test(self, img_metas, img=None, mmp_command=None, **kwargs):
        result = self.extract_img_bev_feat(img, img_metas)
        pred = self.planner_head(result['img_bev_feat'][0], mmp_command)
        return [dict(pred_ego_traj=pred['selected'][i].detach().cpu(),
                     proposals=pred['layers'][-1]['traj'][i].detach().cpu()) for i in range(len(img_metas))]
