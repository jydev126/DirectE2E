"""CPU only. Geometry fixtures and loss gradients, no model or optimizer."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from env.navsim import build_road_sdf_v4 as road
from . import geometry as geo, losses as gt
from .metrics import auc


class TestGT(unittest.TestCase):
    def test_no_cap_or_id_gate(self):
        raw = np.array([[i, 0, 0, 4, 2, 1, 0] for i in range(45)], float)
        raw[1, 3] = 0
        raw[2, 0] = np.nan
        frames = [{'anns':{'gt_boxes': []}} for _ in range(9)]
        frames[-1]['anns']['gt_boxes'] = raw
        with patch.object(road.Scene, '_build_ego_status', return_value=SimpleNamespace(ego_pose=np.zeros(3))):
            steps = geo.future_boxes(frames)
        boxes, valid = geo.padded(steps, 47)
        self.assertEqual(valid.sum(), 43)
        self.assertFalse(valid[:, :7].any())
        self.assertEqual(boxes[42, 7, 0], 44)
        self.assertFalse(valid[43:].any())

    def test_rotated_far_road(self):
        polys = np.array([road.sh.box(-5, 175, 5, 185)])
        with patch.dict(road.MAPS, test=(polys, road.sh.STRtree(polys))):
            grid, ok = geo.raster('test', np.array([0.,0.,np.pi/2]))
        self.assertTrue(ok)
        self.assertGreater(grid[240,800], 0)
        self.assertLess(grid[240,200], 0)

    def setUp(self):
        self.lab = dict(sdf=torch.full((1,*geo.SHAPE), 10.),has_valid_map=torch.tensor([True]),
                        future_boxes=torch.zeros(1,2,8,5),future_valid=torch.zeros(1,2,8,dtype=torch.bool),
                        target=torch.zeros(1,8,3))
        self.layer = dict(traj_8=torch.zeros(1,3,8,3),traj_20=torch.zeros(1,3,20,3))
        self.layer['traj_20'][0,1,:,0] = 250
        self.layer['traj_20'][0,2,:,0] = 150
        self.lab['sdf'][:,:,650:720] = -3
        self.ego = torch.ones(1,2)

    def test_invalid_road_and_gradient(self):
        y = gt.geometric_targets(self.layer,self.lab,self.ego)
        self.assertEqual(y[0,:,0].tolist(), [1.,-1.,0.])
        z = torch.zeros_like(y, requires_grad=True)
        im = torch.zeros(1,3,requires_grad=True)
        loss = gt.scorer_loss(dict(layers=[self.layer],z_safe=z,z_im=im),self.lab,self.ego)
        dz, di = torch.autograd.grad(loss,(z,im))
        self.assertEqual(dz[0,1,0].item(), 0.)
        self.assertTrue((dz[0,1,1:] != 0).all())
        self.assertEqual(di[0,0].item(),di[0,1].item())
        self.assertLess(dz[0,0,0].item(),0)
        self.assertGreater(dz[0,2,0].item(),0)
        self.lab['has_valid_map'].fill_(False)
        self.assertTrue((gt.geometric_targets(self.layer,self.lab,self.ego)[...,0] == -1).all())
        self.assertEqual(auc(np.array([[4,10,2]]),np.array([[1,-1,0]]))['frame'],1.)

    def test_partial_coverage_and_unknown_shape(self):
        self.layer['traj_20'][0,2,3:,0] = 220
        self.assertEqual(gt.geometric_targets(self.layer,self.lab,self.ego)[0,2,0].item(),0.)
        self.lab['sdf'] = torch.zeros(1,288,384)
        with self.assertRaises(ValueError):
            gt.road_distance(self.layer['traj_20'],self.lab)


if __name__ == '__main__':
    unittest.main()
