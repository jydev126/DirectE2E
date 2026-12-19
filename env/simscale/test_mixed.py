"""CPU integration checks with real data, real V4 geometry and depth losses."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from nuplan.database.utils.pointclouds.lidar import LidarPointCloud
from torch.utils.data import DataLoader
from env.e2e.v4_1.data import collate

from env.e2e.v4_data import V4Dataset
from env.e2e.v4l_data import V4LDataset, v4l_features
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
from mmdet3d.models.navsim_planner_v4l import NavsimPlannerV4L

from .cache import data, road
from .loss import head, masked_losses, training_forward, ttc_seconds
from .mixed import mixed


def dataset(large):
    cfg = road.read("configs/e2e/navsim_v4l.json" if large else "configs/e2e/navsim_v4_kinematic.json")
    real = (V4LDataset if large else V4Dataset)(cfg, "train")
    transform = (
        partial(v4l_features, front_hw=real.front_hw, other_hw=real.other_hw) if large else data.features
    )
    return mixed(real, cfg["manifests"], ["recovery0-32"], transform), cfg


class TestMixed(unittest.TestCase):
    def test_cpu_step(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        ds, cfg = dataset(False)
        x, y = next(iter(DataLoader(ds, collate_fn=collate, batch_size=2, sampler=[0, 85109 + 8])))
        controls = torch.from_numpy(np.load(cfg["control_anchors"])["anchors"]).float()
        model = NavsimPlannerV2A(cfg["visual_config"], torch.zeros_like(controls), auxiliary=False)
        model.planner_head = head.V4PlannerHead(model.planner_head, controls, cfg["energy"])
        model.train()
        total, losses, out = training_forward(model, x, y, cfg["loss_weights"])
        for t in [out["z_im"], out["z_safe"]]:
            t.retain_grad()
        depth_grad = torch.autograd.grad(losses["depth"], out["depth"], retain_graph=True)[0]
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )
        self.assertEqual(depth_grad[1].count_nonzero(), 0)
        self.assertTrue(depth_grad[0].count_nonzero() > 0)
        self.assertEqual(out["z_im"].grad[1].count_nonzero(), 0)
        self.assertTrue(out["z_im"].grad[0].count_nonzero() > 0)
        self.assertTrue((out["z_safe"].grad[1].abs().sum(0) > 0).all())
        self.assertFalse(torch.cuda.is_initialized())
        print(
            "CPU V4 backward",
            {k: v.item() for k, v in losses.items()},
            "sum",
            total.item(),
            "safety",
            out["z_safe"].grad[1].abs().sum(0).tolist(),
            "syn_im=0 syn_depth=0",
        )

    def check(self, large):
        ds, cfg = dataset(large)
        i = len(ds.datasets[0])
        self.assertEqual((i, len(ds)), (85109, 85141))
        with patch.object(
            LidarPointCloud, "from_buffer", side_effect=AssertionError("Synthetic LiDAR read")
        ):
            xs, ys = ds[i + 1]
        x, y = next(iter(DataLoader(ds, collate_fn=collate, batch_size=2, sampler=[0, i + 1])))
        self.assertEqual(y["is_synthetic"].tolist(), [False, True])
        self.assertEqual(y["render_anomaly"].tolist(), [False, True])
        self.assertEqual(y["render_risk"].tolist(), [False, True])
        self.assertEqual(y["depth_valid"].tolist(), [True, False])
        self.assertEqual(x["images"].shape, (2, 4, 7, 3, 368, 640) if large else (2, 4, 8, 3, 256, 704))
        if large:
            self.assertEqual(x["front"].shape, (2, 4, 1, 3, 736, 1280))
        for key, t in xs.items():
            torch.testing.assert_close(x[key][1], t)
        for t in [*x.values(), *y.values()]:
            self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(y["sdf"].shape, (2, 480, 880))
        self.assertEqual(y["future_boxes"].shape, (2, y["future_valid"].shape[1], 8, 5))
        self.assertEqual(y["future_valid"].shape, (2, max(ys["future_valid"].shape[0], ds.datasets[0].dataset.capacity), 8))
        self.assertEqual(y["target"].shape, (2, 8, 3))
        for key in ("gt_depth_front", "gt_depth_other") if large else ("gt_depth",):
            self.assertTrue(y[key][0].any())
            self.assertFalse(y[key][1].any())
            y[key][1].fill_(10.0)  # A broken placeholder still must not contribute.
        self.gradients(large, x, y, cfg)

    def gradients(self, large, x, y, cfg):
        torch.manual_seed(7)
        bins = 128 if large else cfg["model"]["depth_net"]["depth_channels"]
        net = SimpleNamespace(
            depth_net=SimpleNamespace(
                loss_depth_weight=0.5, depth_channels=bins, grid_config={"depth": [1, 60, 0.5]}
            )
        )
        cls = NavsimPlannerV4L if large else NavsimPlannerV2A
        net.compute_depth_loss = cls.compute_depth_loss.__get__(net)

        def depth(gt):
            b, c, h, w = gt.shape
            return torch.rand(b, c, bins, h, w).softmax(2).requires_grad_()

        depths = (
            (depth(y["gt_depth_front"]), depth(y["gt_depth_other"]))
            if large
            else (depth(y["gt_depth"]),)
        )
        z = torch.randn(2, 64, 8, 2, requires_grad=True)
        layer = head.KinematicBicycle()(z, x["ego_status"][:, 0])
        im = torch.randn(2, 64, requires_grad=True)
        safe = torch.randn(2, 64, 3, requires_grad=True)
        pred = dict(
            layers=[layer] * 3,
            traj_8_init=layer["traj_8"].detach(),
            z_im=im,
            z_safe=safe,
            depth=depths if large else depths[0],
        )
        losses = masked_losses(net, pred, y, x["ego_status"])
        total = sum(cfg["loss_weights"][k] * v for k, v in losses.items())
        self.assertTrue(torch.isfinite(total))
        total.backward()
        for v in [im, safe, z, *depths]:
            self.assertTrue(torch.isfinite(v.grad).all())
        for v in [im, *depths]:
            self.assertTrue(v.grad[0].abs().sum() > 0)
            self.assertEqual(v.grad[1].count_nonzero(), 0)
        self.assertTrue((safe.grad[1].abs().sum(0) > 0).all())
        syn = dict(
            y, is_synthetic=torch.ones(2, dtype=torch.bool), depth_valid=torch.zeros(2, dtype=torch.bool)
        )
        only = masked_losses(net, pred, syn, x["ego_status"])
        alt = masked_losses(net, pred, syn, x["ego_status"], third_target="ttc")
        g_im, g_safe = torch.autograd.grad(alt["scorer"], (im, safe))
        self.assertEqual(g_im.count_nonzero(), 0)
        self.assertTrue((g_safe.abs().sum(1) > 0).all())
        self.assertEqual(z.grad[1].count_nonzero(), 0)
        ignored = dict(y, target=y["target"].clone())
        ignored["target"][1].fill_(torch.nan)
        again = masked_losses(net, pred, ignored, x["ego_status"])
        for k in losses:
            torch.testing.assert_close(again[k], losses[k])
        for k in ("rec", "smooth", "depth", "road", "veh"):
            self.assertEqual(only[k].item(), 0)
        real = dict(
            y, is_synthetic=torch.zeros(2, dtype=torch.bool), depth_valid=torch.ones(2, dtype=torch.bool)
        )
        plain = masked_losses(net, pred, real, x["ego_status"])
        for k, v in head.generation_losses(pred, real).items():
            torch.testing.assert_close(plain[k], v)
        torch.testing.assert_close(plain["scorer"], head.scorer_loss(pred, real, x["ego_status"]))
        with self.assertRaises(ValueError):
            masked_losses(net, pred, y, x["ego_status"], syn_imi=True)
        with self.assertRaises(ValueError):
            masked_losses(net, pred, dict(y, depth_valid=real["depth_valid"]), x["ego_status"])
        self.assertFalse(torch.cuda.is_initialized())
        print(
            "large",
            large,
            "images",
            tuple(x["images"].shape),
            "total",
            total.item(),
            "safety",
            safe.grad[1].abs().sum(0).tolist(),
            "syn_im",
            im.grad[1].abs().sum().item(),
            "syn_depth",
            [d.grad[1].abs().sum().item() for d in depths],
        )

    def test_ttc(self):
        # The vehicle is clear at +0.5 s, then cuts across the extrapolated
        # trajectory at +1 s. The candidate itself stops at the origin.
        poses = torch.zeros(3, 1, 8, 3)
        ego = torch.tensor([[12.0, 0.0, 0.0, 0.0]] * 3)
        boxes = torch.zeros(3, 1, 8, 5)
        boxes[:, 0, 0] = torch.tensor([9.0, 12.0, 4.0, 2.0, 0.0])
        boxes[:, 0, 1] = torch.tensor([13.0, 0.0, 4.0, 2.0, 0.0])
        boxes[1, 0, 0, 1] = 0.0
        valid = torch.ones(3, 1, 8, dtype=torch.bool)
        valid[2, 0, 1] = False
        t = ttc_seconds(poses, dict(future_boxes=boxes, future_valid=valid), ego)
        torch.testing.assert_close(t[:, 0], torch.tensor([1.0, 0.5, torch.inf]))

    def test_split(self):
        from .cache import frames, train_logs

        _, split = data.split_config()
        val = next(k for k, v in split.items() if v == "val")
        self.assertNotIn(val, train_logs())
        with self.assertRaisesRegex(ValueError, "Not a train log"):
            frames(None, {"source_log": val, "id": "rejected-before-archive-read"})

    def test_v4(self):
        self.check(False)

    def test_v4l(self):
        self.check(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
