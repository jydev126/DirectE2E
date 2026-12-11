"""Behavioral tests for the locked scorer, targets, geometry and lookup coverage."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from env.e2e.listwise_runtime import CanonicalDataset, alternate_native_score, merge_indexed, summarize_selection
from env.e2e.listwise_cache import METRICS, atomic_json, binding, digest, identity, save_shard
from mmdet3d.models.fbbev.planner_head.mmp_geometry import sample_bev
from mmdet3d.models.fbbev.planner_head.navsim_listwise_losses import imitation_target, listwise_losses
from mmdet3d.models.fbbev.planner_head.navsim_listwise_scorer import NavsimListwiseScorer, listwise_score
from mmdet3d.models.navsim_listwise_planner import NavsimListwisePlanner


class ScorerTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.model = NavsimListwiseScorer().eval()
        self.bev = torch.randn(2, 256, 128, 128)
        self.poses = torch.randn(2, 64, 8, 3)
        self.ego = torch.randn(2, 4)
        self.command = torch.eye(4)[:2]

    def test_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 3665958)
        self.assertEqual(self.model.parameter_counts(), dict(trajectory=296192, local=598816,
            global_bev=66560, ego=33792, blocks=2107904, out_norm=512, sub_heads=330245, command=100096, imitation=131841))

    def test_body_rotation_and_cell_centres(self):
        poses = torch.tensor([[[[10., 20., math.pi / 2]]]])
        pts = self.model.body_points(poses)[0, 0, 0]
        expected = torch.stack((20 + self.model.body_offsets[:, 0], 10 - self.model.body_offsets[:, 1]), -1).flip(-1)
        torch.testing.assert_close(pts, expected)
        bev = torch.arange(128 * 128).float().reshape(1, 1, 128, 128)
        points = torch.tensor([[[-15.75, -31.75], [-15.25, -31.75], [-15.75, -31.25], [100., 100.]]])
        torch.testing.assert_close(sample_bev(bev, points).flatten(), torch.tensor([0., 1., 128., 0.]))

    def test_command_isolation_and_null(self):
        with torch.no_grad():
            a = self.model(self.bev, self.poses, self.ego, self.command)
            b = self.model(self.bev, self.poses, self.ego, self.command.flip(-1))
            self.assertTrue(torch.equal(a['z_sub'], b['z_sub']))
            self.assertFalse(torch.equal(a['z_im'], b['z_im']))
            null = torch.ones(2, 1)
            a = self.model(self.bev, self.poses, self.ego, self.command, null)
            b = self.model(self.bev, self.poses, self.ego, self.command.flip(-1), null)
            self.assertTrue(torch.equal(a['z_sub'], b['z_sub']))
            self.assertTrue(torch.equal(a['z_im'], b['z_im']))

    def test_permutation_and_single_score(self):
        perm = torch.randperm(64)
        with torch.no_grad():
            a = self.model(self.bev, self.poses, self.ego, self.command)
            b = self.model(self.bev, self.poses[:, perm], self.ego, self.command)
        for key in ('z_sub', 'z_im', 'score'):
            torch.testing.assert_close(a[key][:, perm], b[key], rtol=1e-5, atol=2e-6)
        self.assertTrue(torch.equal(a['selected'], listwise_score(a['z_sub'], a['z_im']).argmax(-1)))

    def test_loss_reference_order_temperature_and_ddc(self):
        z = torch.randn(2, 64, 5, requires_grad=True)
        im = torch.randn(2, 64, requires_grad=True)
        metric = torch.rand(2, 64, 7)
        ade = torch.rand(2, 64)
        out = dict(z_sub=z, z_im=im)
        loss = listwise_losses(out, metric, ade)
        p = metric[..., 6].double().div(.1).softmax(-1)
        q = listwise_score(z, im).double().div(.1).softmax(-1)
        ref = (p * (p.log() - q.log())).sum(-1).mean()
        torch.testing.assert_close(loss['rank'].double(), ref, rtol=1e-5, atol=1e-6)
        prob = z.sigmoid()
        subref = -(metric[..., :5] * prob.log() + (1 - metric[..., :5]) * (1 - prob).log()).mean()
        torch.testing.assert_close(loss['sub'], subref)
        metric[..., 5] = 1 - metric[..., 5]
        self.assertTrue(torch.equal(loss['total'], listwise_losses(out, metric, ade)['total']))
        targets = imitation_target(torch.tensor([[0., .5, 1.]]))
        torch.testing.assert_close(targets.sum(-1), torch.ones(1))
        self.assertAlmostEqual((targets[0, 1] / targets[0, 0]).item(), math.exp(-.5), places=6)
        extreme = listwise_score(torch.full((1, 64, 5), -1000.), torch.full((1, 64), 1000.))
        self.assertTrue(torch.isfinite(extreme).all())

    def test_gradients_and_freeze_wrapper(self):
        class Generator(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(256)
            def encode_bev(self, features):
                return self.bn(features['bev'])
        wrapper = NavsimListwisePlanner(Generator(), self.model).train()
        before = {k: v.clone() for k, v in wrapper.generator.state_dict().items()}
        self.assertTrue(all(not m.training for m in wrapper.generator.modules()))
        opt = torch.optim.AdamW(wrapper.scorer.parameters(), lr=1e-4)
        output = wrapper(dict(bev=self.bev, ego_status=self.ego, command=self.command), self.poses)
        losses = listwise_losses(output, torch.rand(2, 64, 7), torch.rand(2, 64))
        losses['total'].backward()
        for name, p in wrapper.scorer.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, name)
        opt.step()
        self.assertTrue(all(p.grad is None for p in wrapper.generator.parameters()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in wrapper.generator.state_dict().items()))

    def test_lookup_tail_duplicates_and_native_formula(self):
        parts = [dict(indices=np.array([0, 2, 4]), selected=np.array([1, 3, 5])),
                 dict(indices=np.array([1, 3]), selected=np.array([2, 4]))]
        merged = merge_indexed(parts, 5)
        self.assertEqual(merged['selected'].tolist(), [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError): merge_indexed(parts + parts[:1], 5)
        with self.assertRaises(ValueError): merge_indexed(parts[:1], 5)
        metrics = np.random.default_rng(0).uniform(size=(5, 64, 7))
        result = summarize_selection(metrics, merged['selected'])
        self.assertAlmostEqual(result['means']['PDMS'], metrics[np.arange(5), merged['selected'], 6].mean())
        z, im = torch.randn(2, 64, 6), torch.randn(2, 64)
        score = alternate_native_score(dict(z_safe=z, z_im=im))
        z[..., 5] = -1000
        self.assertTrue(torch.equal(score, alternate_native_score(dict(z_safe=z, z_im=im))))

    def test_canonical_scored_raw_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'manifests_v3/val_manifest.json'
            ident = dict(files={})
            record = dict(token='token', split='val', index=0, log='log')
            atomic_json(path, dict(schema=1, split='val', shard_size=256, records=[record],
                                   identity=ident, identity_sha256=identity(ident)))
            config = dict(stage1_root=tmp, val_manifest_sha256=digest(path), stage1_identity=identity(ident))
            arrays = dict(tokens=np.array(['token']), poses64=np.zeros((1,64,8,3),np.float32),
                target=np.zeros((1,8,3),np.float32), ade=np.zeros((1,64),np.float32), selected=np.zeros(1,np.int64),
                native_score=np.zeros((1,64),np.float32), ego_status=np.zeros((1,4),np.float32), command=np.zeros((1,4),np.float32))
            raw = root / 'raw/val/shard_00000.npz'
            scored = root / 'all64/val/shard_00000.npz'
            save_shard(raw, arrays, binding(path))
            arrays.update(metrics=np.ones((1,64,7),np.float32), metric_names=np.array(METRICS))
            save_shard(scored, arrays, dict(binding(path), raw_sha256=digest(raw)), scored=True)
            data = CanonicalDataset(config, 'val', verify_sources=False, load_images=False)
            self.assertEqual(len(data), 1)
            save_shard(scored, arrays, dict(binding(path), raw_sha256='drift'), scored=True)
            with self.assertRaises(ValueError): CanonicalDataset(config, 'val', verify_sources=False, load_images=False)
            with self.assertRaises(ValueError): CanonicalDataset(config, 'navtest', verify_sources=False, load_images=False)


if __name__ == '__main__':
    unittest.main()
