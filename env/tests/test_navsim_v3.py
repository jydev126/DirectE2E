"""Run on the project server via launch_v2a.sh. Synthetic CPU and real guarded PPU checks."""
import argparse
import functools
import math
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate
from env.e2e.v3_data import V3Dataset, read, save
from env.e2e.v3_runtime import build, setup, move, training_forward, DeterministicSampling
from mmdet3d.models.fbbev.planner_head import physical_potential_losses as p
from mmdet3d.models.fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A
from mmdet3d.models.fbbev.planner_head.navsim_v3_planner_head import V3PlannerHead, progress, energy

PROOF = {}


def scene():
    gt = torch.zeros(1, 8, 3)
    gt[..., 0] = torch.arange(1, 9)
    boxes = torch.tensor([4., .7, 4., 2., .3]).expand(1, 1, 8, 5).clone()
    ramp = (torch.arange(288) * .25 - 35.875 + 1.1)[:, None].expand(288, 288)
    return dict(target=gt, sdf=ramp[None].clone(), has_valid_map=torch.ones(1, dtype=torch.bool),
                future_boxes=boxes, future_valid=torch.ones(1, 1, 8, dtype=torch.bool),
                pseudo=torch.zeros(1, 6, 8, 2), pseudo_valid=torch.zeros(1, 6, dtype=torch.bool),
                sample_weight=torch.ones(1))


def finite_nonzero(t):
    assert torch.isfinite(t).all() and t.norm() > 0


@functools.lru_cache(maxsize=1)
def real_predictions():
    """One shared real forward/backward. Only the detached CPU coordinates and labels survive."""
    dataset = V3Dataset(CFG, 'train')
    features, labels = move(default_collate([dataset[0], dataset[1]]), DEVICE)
    model = build(CFG, ARGS.nuimages).to(DEVICE).train()
    assert not hasattr(model, 'aux_heads')
    out, raw, weighted = training_forward(model, model, features, labels, CFG)
    assert out['bev'].shape == (2, 256, 128, 128)
    poses = out['layers'][-1]['poses']
    assert poses.shape == (2, 64, 8, 3)
    sum(weighted.values()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters() if t.requires_grad)
    PROOF.update(real_losses={k:v.item() for k,v in raw.items()}, real_train_tokens=dataset.tokens[:2])
    keys = ('target', 'has_valid_map', 'sdf', 'future_boxes', 'future_valid')
    return poses.detach().cpu(), {k:labels[k].cpu() for k in keys}


def independent_clearance(poses, labels):
    """Independent FP64 image interpolation and OBB query for the original point identities."""
    from scipy.ndimage import map_coordinates
    a = poses.detach().numpy().astype(np.float64)
    yaw = a[..., 2]
    e = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    points = a[..., None, :2] + e[..., None, :] * np.array([-.480, .814, 2.108, 3.402])[:, None]
    radius = np.hypot(.647, 1.1485)
    row = (points[..., 1] + 36.) * 4. - .5
    col = (points[..., 0] + 20.) * 4. - .5
    road = np.stack([map_coordinates(s.double().numpy(), [r, c], order=1, mode='nearest')
                     for s, r, c in zip(labels['sdf'], row, col)]) - radius
    boxes = labels['future_boxes'].numpy().astype(np.float64).transpose(0, 2, 1, 3)
    delta = points[..., None, :] - boxes[:, None, :, None, :, :2]
    cs, sn = np.cos(boxes[..., 4]), np.sin(boxes[..., 4])
    axes = np.stack([np.stack([cs, sn], -1), np.stack([-sn, cs], -1)], -2)
    local = np.einsum('bktcji,btjdi->bktcjd', delta, axes)
    q = np.abs(local) - .5 * boxes[:, None, :, None, :, 2:4]
    collision = np.sqrt((np.maximum(q, 0.)**2).sum(-1) + 1e-8) - 1e-4
    collision += np.minimum(q.max(-1), 0.) - radius
    return road, collision


class Contracts(unittest.TestCase):
    def test_chomp(self):
        d = torch.tensor([-2., 0., .25, .5, .6, -.1, .25, 0.], requires_grad=True)
        c = p.chomp(d, torch.tensor([.5] * 5 + [0., 1e-4, 0.]))
        torch.testing.assert_close(c, torch.tensor([2.25, .25, .0625, 0., 0., .1, 0., 0.]))
        torch.testing.assert_close(torch.autograd.grad(c.sum(), d)[0],
                                   torch.tensor([-1., -1., -.5, 0., 0., -1., 0., 0.]))
        for x in (0., .5):
            v = torch.tensor([x-1e-6, x+1e-6], requires_grad=True)
            g = torch.autograd.grad(p.chomp(v, .5).sum(), v)[0]
            self.assertLess(float((g[0]-g[1]).abs()), 3e-6)

    def test_rotated_distance(self):
        # Include an exact face point. The prescribed smoothed outer norm has a
        # derivative kink at the face, so check both one-sided differences there.
        box = torch.tensor([1., 2., 4., 2., .37])
        for u, v in ((.4, .7), (2.7, .3), (3., 1.8)):
            r = torch.tensor([[math.cos(.37), -math.sin(.37)], [math.sin(.37), math.cos(.37)]])
            xy = box[:2] + r @ torch.tensor([u, v])
            z = torch.cat([xy, box]).requires_grad_()
            fn = lambda t: p.box_distance(t[:2], t[2:])
            analytical = torch.autograd.grad(fn(z), z)[0]
            numerical = torch.stack([(fn(z+h)-fn(z-h))/.002 for h in torch.eye(7)*.001])
            torch.testing.assert_close(analytical, numerical, atol=5e-4, rtol=2e-3)
        box[4] = 0.
        face = torch.tensor([3., 2.], requires_grad=True)
        f = lambda x: p.box_distance(x, box, 0.)
        self.assertEqual(f(face).item(), 0.)
        self.assertTrue(torch.isfinite(torch.autograd.grad(f(face), face)[0]).all())
        h = torch.tensor([1e-5, 0.])
        self.assertAlmostEqual(float(-f(face.detach()-h)/h[0]), 1., places=2)
        self.assertLess(float(f(face.detach()+h)/h[0]), .06)

    def test_gt_zero_and_absolute(self):
        y = scene()
        for shift in (0., 10.):
            gt = y['target'].clone()
            gt[..., 1] += shift
            path = gt[:, None].expand(-1, 64, -1, -1).clone().requires_grad_()
            loss = sum(p.potentials(path, y, p.references(gt, y)))
            self.assertEqual(loss.item(), 0.)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, path)[0]).all())
            labels = p.geometric_targets(path, y, torch.zeros(1, 4))
            self.assertTrue((labels == (shift > 0)).all())
        self.assertAlmostEqual(p.relative_cost(torch.tensor(-.6), torch.tensor(-.2), .5).item(), .4, places=6)

    def test_bounds_empty(self):
        y = scene()
        for n in (1, 0):
            y['future_boxes'] = y['future_boxes'][:, :n].fill_(float('nan'))
            y['future_valid'] = y['future_valid'][:, :n].fill_(False)
            path = torch.full((1, 64, 8, 3), 90., requires_grad=True)
            loss = sum(p.potentials(path, y, p.references(y['target'], y)))
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(torch.autograd.grad(loss, path)[0].abs().max().item(), 0.)
        pts = torch.tensor([[-19.875, -35.875], [51.875, 35.875], [-19.876, 0.], [0., 35.876]])
        d, mask = p.road_distance(pts.view(1, 1, 1, 4, 2), y)
        self.assertEqual(mask.flatten().tolist(), [True, True, False, False])
        self.assertAlmostEqual(d.flatten()[0].item(), -35.875 + 1.1 - p.RADIUS, places=4)

    def test_pair_and_standstill(self):
        z = torch.tensor([[1., 0.], [3., 1.]], requires_grad=True)
        y = torch.tensor([[1., 0.], [1., 1.]])
        torch.testing.assert_close(p.pair_loss(z, y), F.softplus(torch.tensor(-1.)))
        empty = p.pair_loss(z, torch.ones_like(y))
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(torch.autograd.grad(empty, z)[0].abs().max().item(), 0.)
        poses = torch.zeros(1, 64, 8, 3)
        poses[0, 0, -1, 0] = 40.
        self.assertEqual(progress(poses, torch.zeros(1, 64)).max().item(), 0.)
        poses[0, 1, -1, 0] = 40.
        self.assertAlmostEqual(progress(poses, torch.zeros(1, 64)).max().item(), 40./41., places=6)
        ego = torch.tensor([[2., 0., 0., 0.]])
        self.assertLess(p.smoothness(scene()['target'][:, None], ego).item(), 1e-6)

    def test_probe_and_speed(self):
        y = scene()
        y['future_boxes'][0, 0] = torch.tensor([7., 0., .2, .2, 0.])
        y['future_valid'][:, :, 1:] = False
        path = y['target'][:, None]
        moving = p.geometric_targets(path, y, torch.tensor([[2., 0., 0., 0.]]))
        self.assertEqual(moving.flatten().tolist(), [0., 1., 0.])
        stopped = p.geometric_targets(path, y, torch.zeros(1, 4))
        self.assertEqual(stopped.flatten().tolist(), [0., 1., 1.])

    def test_adjoint(self):
        for padding in ('zeros', 'border'):
            x = torch.randn(2, 3, 8, 8)
            grid = torch.randn(2, 19, 2, 2)
            def sample(dev, native=False):
                a = x.to(dev).detach().requires_grad_()
                g = grid.to(dev).detach().requires_grad_()
                def fn():
                    return F.grid_sample(a, g, padding_mode=padding, align_corners=False)
                if native:
                    out = fn()
                else:
                    with DeterministicSampling():
                        out = fn()
                return (out, *torch.autograd.grad(out.square().sum(), (a, g)))
            ref = sample('cpu', True)
            for dev in ('cpu', DEVICE):
                run = sample(dev)
                repeated = sample(dev)
                for actual, again, expected in zip(run, repeated, ref):
                    torch.testing.assert_close(actual.cpu(), expected, atol=5e-5, rtol=5e-5)
                    self.assertTrue(torch.equal(actual, again))

    def test_isolation_and_permutation(self):
        head = V3PlannerHead(NavsimMMPHeadV2A(torch.randn(64, 8, 2)), {}).eval()
        # The original displacement and yaw output matrices start at exactly zero.
        for layer in head.layers:
            for m in (layer.displacement, layer.heading):
                torch.nn.init.normal_(m.weight, std=.0005)
        bev = torch.randn(1, 256, 128, 128, requires_grad=True)
        ego = torch.tensor([[3., 0., 0., 0.]])
        cmd = torch.eye(4)
        y = scene()
        pred = head(bev, ego, cmd[:1])
        poses = pred['layers'][-1]['poses']
        with torch.no_grad():
            reference = head(bev, ego, cmd[:1])
            changed = head(bev, ego, cmd[1:2])
            self.assertTrue(torch.equal(changed['z_safe'], reference['z_safe']))
            self.assertFalse(torch.equal(changed['z_im'], reference['z_im']))
            perm = torch.randperm(64)
            other = head(bev, ego, cmd[:1], perm)
            for a, b, c in zip(reference['layers'], changed['layers'], other['layers']):
                self.assertTrue(torch.equal(a['poses'], b['poses']))
                torch.testing.assert_close(a['poses'][:, perm], c['poses'], atol=2e-5, rtol=2e-5)
            for name in ('z_safe', 'z_im', 'score'):
                torch.testing.assert_close(reference[name][:, perm], other[name], atol=2e-5, rtol=2e-5)
            s = energy(reference['layers'][-1]['poses'], ego, reference['z_safe'], reference['z_im'])
            torch.testing.assert_close(reference['score'], s['score'])
        gen = p.generation_losses(pred['layers'], y, ego)
        grads = torch.autograd.grad(sum(gen.values()), (poses, bev), retain_graph=True)
        for t in grads:
            finite_nonzero(t)
        score = p.scorer_loss(pred, y, ego)
        cg, bg, wg = torch.autograd.grad(score, (poses, bev, head.layers[-1].displacement.weight), allow_unused=True)
        assert cg is None and wg is None
        finite_nonzero(bg)
        PROOF.update(gen_coords=grads[0].norm().item(), gen_bev=grads[1].norm().item(),
                     scorer_coords=0., scorer_bev=bg.norm().item())

    def test_real_ppu(self):
        real_predictions()
        self.assertTrue(all(math.isfinite(v) for v in PROOF['real_losses'].values()))

    def test_six_weight_linearity(self):
        """Hold the forward graph fixed. Exercise the actual depth BCE and all five planner losses."""
        from env.e2e.v3_train import KEYS
        # CPU-only fixture. Avoid the zero BEV Jacobian of a freshly initialized displacement head.
        model = build(CFG, ARGS.nuimages).eval().requires_grad_(False)
        for layer in model.planner_head.layers:
            for linear in (layer.displacement, layer.heading):
                torch.nn.init.normal_(linear.weight, std=.0005)
        bev = torch.randn(1, 256, 128, 128, requires_grad=True)
        ego = torch.tensor([[3., 0., 0., 0.]])
        frozen = model.planner_head(bev, ego, torch.eye(4)[:1])
        frozen['bev'] = bev
        frozen['depth'] = torch.randn(1, 1, 118, 2, 2).softmax(2).requires_grad_()
        labels = dict(scene(), gt_depth=torch.full((1, 1, 2, 2), 8.5))
        cases = [dict(depth=.5, rec=1., road=1., veh=1.5, smooth=.2, scorer=1.),
                 dict(depth=.5, rec=1., road=15., veh=25., smooth=.05, scorer=1.),
                 dict(depth=.25, rec=2., road=3., veh=4., smooth=.15, scorer=.5)]
        baseline = {}
        proof = []
        for weights in cases:
            # Depth's internal coefficient is bound to the same value during model construction.
            model.depth_net.loss_depth_weight = weights['depth']
            _, raw, weighted = training_forward(lambda *a, **kw: frozen, model, {'ego_status':ego},
                                                 labels, dict(CFG, loss_weights=weights))
            self.assertEqual(tuple(raw), KEYS)
            coefs = torch.autograd.grad(sum(weighted.values()), tuple(raw.values()), retain_graph=True)
            torch.testing.assert_close(torch.stack(coefs), torch.tensor(list(weights.values())), atol=0., rtol=0.)
            record = {}
            for k in KEYS:
                activation = frozen['depth' if k == 'depth' else 'bev']
                g, = torch.autograd.grad(raw[k], activation, retain_graph=True)
                wg, = torch.autograd.grad(weighted[k], activation, retain_graph=True)
                finite_nonzero(g)
                baseline.setdefault(k, (raw[k].item(), g.norm().item()))
                self.assertEqual((raw[k].item(), g.norm().item()), baseline[k])
                expected = g * weights[k]
                rel_error = ((wg-expected).norm() / expected.norm()).item()
                self.assertLess(rel_error, 1e-5)
                record[k] = dict(raw=raw[k].item(), raw_grad=g.norm().item(), weighted_grad=wg.norm().item(),
                                 total_coefficient=coefs[KEYS.index(k)].item(), relative_error=rel_error)
            proof.append(record)
        PROOF['weight_linearity'] = proof

    def test_real_cache_direction(self):
        poses, labels = real_predictions()
        ref = p.references(labels['target'], labels)
        initial = independent_clearance(poses, labels)
        proof = dict(tokens=PROOF['real_train_tokens'], candidates=128, step=.1, fixed_yaw=True)
        for i, name in enumerate(('road', 'veh')):
            xy = poses[..., :2].clone().requires_grad_()
            def evaluate(points):
                paths = torch.cat((points, poses[..., 2:]), -1)
                road, col, hw = p.potentials(paths, labels, ref)
                dr, valid, dc, _, good = p.distances(paths.detach(), labels)
                if i == 0:
                    return road, dr, valid, paths
                return col + .5 * hw, dc, good.unsqueeze(-2).expand_as(dc), paths
            loss, before, valid, _ = evaluate(xy)
            mask = valid & (before < 0.)
            self.assertTrue(mask.any())
            grad, = torch.autograd.grad(loss, xy)
            finite_nonzero(grad)
            new_loss, after, valid_new, new = evaluate(xy.detach() - .1 * grad)
            self.assertTrue(valid_new[mask].all())
            metrics = dict(violations=int(mask.sum()), grad_norm=grad.norm().item(),
                           energy=[loss.item(), new_loss.item()])
            for key, pair in (('fp32', (before[mask].numpy(), after[mask].numpy())),
                              ('reference', (initial[i][mask.numpy()], independent_clearance(new, labels)[i][mask.numpy()]))):
                metrics[key] = dict(min_m=[float(a.min()) for a in pair],
                                    mean_m=[float(a.astype(np.float64).mean()) for a in pair])
                for old, updated in metrics[key].values():
                    self.assertGreater(updated, old, (name, metrics))
                np.testing.assert_allclose(pair[0], before[mask].numpy(), atol=3e-5, rtol=0)
                np.testing.assert_allclose(pair[1], after[mask].numpy(), atol=3e-5, rtol=0)
            self.assertLess(new_loss.item(), loss.item(), (name, metrics))
            proof[name] = metrics
        PROOF['direction'] = proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('config', 'nuimages', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    ARGS = parser.parse_args()
    CFG = read(ARGS.config)
    DEVICE, PROOF['device'] = setup()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2, failfast=True).run(suite)
    save(ARGS.out, dict(tests=result.testsRun, passed=result.wasSuccessful(), **PROOF))
    raise SystemExit(int(not result.wasSuccessful()))
