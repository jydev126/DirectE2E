"""Geometry, masks, isolation and export checks independent of training."""
import io
import unittest

import numpy as np
import torch
from torch import nn
from env.e2e.build_ego3d_cache import (filter_and_pack_frame_tokens,
    pool_depth_quantile_and_backproject, scale_intrinsics, DIM, GRID)
from env.e2e.v5a_common import audit, planner_type
from env.e2e.v3_data import read


def new_model():
    return planner_type()(read('configs/e2e/navsim_v4_kinematic.json')['energy'])


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ego, command, feat, pos, valid):
        result = self.model(ego, command, feat, pos, valid)
        return result['poses'], result['score'], result['candidates']


def inputs():
    return (torch.tensor([[8., 0., 0., 0.]]), torch.tensor([[0., 1., 0., 0.]]),
            torch.randn(1, 3584, 384).half(), torch.randn(1, 3584, 3).half(),
            (torch.arange(3584) < 1523)[None])


class V5ATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)

    def test_quantile_geometry(self):
        k = np.array([[100., 0., 42.], [0., 100., 24.], [0., 0., 1.]])
        self.assertEqual(scale_intrinsics(k, (49, 85), (98, 170))[0, 0], 200)
        depth = np.random.default_rng(0).uniform(.5, 150., (1, 49, 85)).astype('f')
        depth[0, :3, :3] = np.inf
        pose = np.array([[0, 0, 1, 1], [-1, 0, 0, 0], [0, -1, 0, 1], [0, 0, 0, 1.]])
        points, pooled, err = pool_depth_quantile_and_backproject(depth, k[None], pose[None])
        self.assertLess(err, 1.e-6)
        self.assertTrue(np.isinf(pooled[0, 0, 0]))
        self.assertAlmostEqual(float(pooled[0, -1, -1]), float(np.quantile(depth[0,-4:,-4:], .25)), places=4)
        np.testing.assert_allclose(points[0, 8, 14, 0], 1.+pooled[0, 8, 14])
        self.assertLess(points[0, 8, 14, 1], 0.)

    def test_filter_and_order(self):
        features = np.zeros((8, *GRID, DIM))
        xyz = np.zeros((8, *GRID, 3))
        depth = np.zeros((8, *GRID))
        xyz[:, 0, 0, 0] = [150., 150.1, .5, 80., 120., 12., .49, 170.]
        xyz[5, 0, 0, 2] = 4.51
        depth[:, 0, 0] = xyz[:, 0, 0, 0]
        f, stats = filter_and_pack_frame_tokens(features, xyz, depth)
        self.assertEqual(stats['kept'], 4)
        np.testing.assert_array_equal(np.flatnonzero(f['valid_mask']), np.array([0, 2, 3, 4])*448)
        np.testing.assert_array_equal(f['ego_xyz'][::448, 0], [150., 0., .5, 80., 120., 0., 0., 0.])

    def test_attention(self):
        model = new_model()
        self.assertTrue(audit(model))
        attn = model.layers[0].cross
        self.assertEqual(attn.rope.dims, (14, 12, 6))
        q = torch.randn(2, 64, 256, requires_grad=True)
        xyh = torch.randn(2, 64, 8, 3, requires_grad=True)
        mask = torch.ones(2, 32, dtype=torch.bool)
        mask[0] = False
        mask[1, -4:] = False
        feat = torch.randn(2, 32, 256, requires_grad=True)
        pos = torch.randn(2, 32, 3)
        out = attn(q, feat, xyh, pos, mask)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(out[0].abs().max().item(), 0.)
        out[..., 0].sum().backward()
        self.assertIsNone(xyh.grad)
        self.assertGreater(feat.grad.abs().max().item(), 0.)
        self.assertEqual(feat.grad[~mask].abs().max().item(), 0.)
        self.assertGreater(attn.in_proj_weight.grad.norm().item(), 0.)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            blind = attn(q, feat, xyh, pos, torch.zeros_like(mask))
            self.assertEqual(blind.abs().max().item(), 0.)

    def test_rotary_phase(self):
        rope = new_model().layers[0].cross.rope
        x = torch.zeros(1, 1, 1, 32)
        x[..., [0, 14, 26]] = 1.
        angle = torch.tensor([1., -2., 3.])
        y = rope(x, (10*angle).reshape(1, 1, 1, 3)).flatten()
        torch.testing.assert_close(y[[0, 14, 26]], angle.cos())
        torch.testing.assert_close(y[[7, 20, 29]], angle.sin())
        torch.testing.assert_close(y.norm(), x.norm())
        self.assertAlmostEqual(float(rope.freq0[1]), 1000.**(-2./14), places=6)

    @torch.no_grad()
    def test_mask_and_command_isolation(self):
        model = new_model().eval()
        ego, cmd, feat, xyz, valid = inputs()
        # Exercise both local sampling and the five attention modules.
        feat, xyz, valid = feat[:, :128], xyz[:, :128], valid[:, :128]
        valid[:, 96:] = False
        normal = model(ego, cmd, feat, xyz, valid)
        altered = model(ego, cmd.roll(1, -1), feat.masked_fill(~valid[..., None], 200.),
                        xyz.masked_fill(~valid[..., None], 15.), valid)
        for key in ('candidates', 'z_safe'):
            torch.testing.assert_close(normal[key], altered[key], rtol=0., atol=0.)
        self.assertGreater((normal['z_im'] - altered['z_im']).abs().max().item(), 0.)
        blank = torch.zeros_like(valid)
        blind_a = model(ego, cmd, feat, xyz, blank)
        blind_b = model(ego, cmd, -feat, -xyz, blank)
        torch.testing.assert_close(blind_a['score'], blind_b['score'], rtol=0., atol=0.)
        torch.testing.assert_close(blind_a['candidates'], blind_b['candidates'], rtol=0., atol=0.)

    def test_stop_and_best(self):
        from env.e2e.v5a_val import update_curve
        curve = []
        seq = [.89, .889, .887, .888, .9, .89999, .89999, .899, .898, .897]
        status = [update_curve(curve, dict(epoch=i+1, val_score=v)) for i, v in enumerate(seq)]
        self.assertEqual([r['drop_count'] for r in curve], [0, 1, 2, 0, 0, 1, 0, 1, 2, 3])
        self.assertEqual([i+1 for i, (best, _) in enumerate(status) if best], [1, 5])
        self.assertEqual([i+1 for i, (_, stop) in enumerate(status) if stop], [10])
        with self.assertRaises(ValueError):
            update_curve(curve, dict(epoch=11, val_score=float('nan')))

    def test_one_epoch_override(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from env.e2e.v5a_val import requested_stop, save
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            curve = [dict(epoch=1, val_score=.87), dict(epoch=2, val_score=.86999)]
            self.assertFalse(requested_stop(curve, work))
            save(work/'stop_if_epoch_drops.json', dict(epoch=2, previous_score=.87))
            self.assertTrue(requested_stop(curve, work))
            for value in (.87, .87001):
                curve[-1]['val_score'] = value
                self.assertFalse(requested_stop(curve, work))
            curve.append(dict(epoch=3, val_score=.86))
            self.assertFalse(requested_stop(curve, work))

    @torch.no_grad()
    def test_local_occlusion(self):
        from env.e2e.v5a_navtest import foreground, paired_forward
        boxes = np.array([[75,0,1,4,2,2,0], [10,4,1,4,2,2,np.pi/2], [72,0,1,4,2,2,0],
                          [5,0,1,1,1,2,0], [-10,4,1,4,2,2,0]])
        points = np.array([[75,0,1], [10,5.5,1], [11.5,4,1], [72,0,1], [72,0,3],
                           [72,0,1], [-10,4,1]])
        data = dict(ego_xyz=points, valid_mask=np.arange(7)!=5)
        lead, masks = foreground(data, dict(gt_boxes=boxes,
                                gt_names=['vehicle','pedestrian','car','traffic_cone','car']))
        self.assertEqual(lead, 72.)
        np.testing.assert_array_equal(np.argwhere(masks), [[0,3],[1,1]])
        ego, cmd, feat, xyz, valid = inputs()
        x = dict(ego_status=ego, command=cmd, dino_feat=feat[:,:64],
                 ego_xyz=xyz[:,:64], valid_mask=valid[:,:64])
        mask = torch.zeros(1,2,64,dtype=torch.bool)
        mask[0,0,:7] = torch.from_numpy(masks[0])
        values = paired_forward(new_model().eval(), x, mask)
        np.testing.assert_array_equal(values['patch_count'], [[1,0]])
        np.testing.assert_array_equal(values['poses'], values['adjacent_poses'])
        self.assertGreater(values['lead_feature_collision'][0], 0.)

    def test_gate_bounds(self):
        from env.e2e.v5a_train import gate_decision
        rows = [dict(step=i+1, ratio=.05 if i%2 else 5., finite=True) for i in range(100)]
        peers = [dict(physical=i, modules_checked=175, blind=dict(poses=1., score=1.),
                      peak_gib=26.99) for i in range(4, 8)]
        self.assertTrue(gate_decision(rows, peers)['passed'])
        peers[0]['peak_gib'] = 27.
        self.assertFalse(gate_decision(rows, peers)['passed'])
        peers[0]['peak_gib'] = 2.
        rows[19]['ratio'] = .049
        self.assertEqual(gate_decision(rows, peers)['bad_steps'], [20])
        self.assertFalse(gate_decision(rows, peers)['passed'])

    def test_onnx(self):
        import onnx
        fast = torch.backends.mha.get_fastpath_enabled()
        self.addCleanup(torch.backends.mha.set_fastpath_enabled, fast)
        torch.backends.mha.set_fastpath_enabled(False)
        output = io.BytesIO()
        torch.onnx.export(Export(new_model().eval()).eval(), inputs(), output,
                          opset_version=18, dynamo=False)
        model = onnx.load_from_string(output.getvalue())
        onnx.checker.check_model(model)
        self.assertTrue(all(node.domain in ('', 'ai.onnx') for node in model.graph.node))


if __name__ == '__main__':
    unittest.main()
