"""CPU tests include the original nine cases without invoking their evidence writer."""
import os
import unittest
from unittest.mock import patch

import torch

from env.e2e import test_v5d as original
from env.e2e.v5b_train import training_forward
from .common import WORK, base, build, config, early_stop, keep_history, read, save, sources
from .data import plan
from .windows import time_axis
from directe2e_heads.temporal_v5d import (FIELDS, continuous_occlusion, evidence, need_weight,
    project, representatives, support_weight, transform, visibility)

CFG = config()
RESULT = {}


def sample():
    x = original.inputs()
    x['depth_shell'].fill_(10.)
    x.update(history_index=torch.tensor([[1, 2, 3]]), age=torch.tensor([[1.5, 1., .5]]),
             ego_to_current=torch.eye(4).repeat(1, 4, 1, 1), history_valid=torch.ones(1, 3, dtype=torch.bool),
             keep_history=torch.ones(1, dtype=torch.bool))
    for k in FIELDS:
        x['history_'+k] = x[k].expand(3, *x[k].shape[1:])
    x['history_depth_shell'] = torch.full_like(x['history_depth_shell'], 20.)
    return x


def activate(net):
    with torch.no_grad():
        original.activate(net)
        net.temporal.out.weight.normal_(0, .01)
        net.temporal.out.bias.fill_(.01)
        net.road_history_head.out.weight.normal_(0, .2)
    return net.eval()


class Temporal(unittest.TestCase):
    def setUp(self):
        base.precision()

    def test_plan(self):
        rows = [dict(scope=key, keys=list(range(i, i+4))) for key, i in
                [(('log', 0), 0), (('log', 0), 1), (('log', 1), 1), (('other', 0), 1)]]
        _, _, unique, inverse = plan(rows)
        self.assertEqual(len(unique), 13)
        self.assertEqual(inverse[1, 2].item(), 0)
        self.assertEqual(time_axis([0, 450000, 1000000, 1500000]), [1.5, 1.05, .5])
        with self.assertRaises(ValueError):
            time_axis([0, 2, 1, 3])
        with self.assertRaises(ValueError):
            build(CFG, global_history=False)

    def test_geometry(self):
        m = torch.tensor([[[0., -1., 0., 2.], [1., 0., 0., 3.], [0., 0., 1., 0.], [0., 0., 0., 1.]]])
        p = torch.tensor([[[2., 1., 0.], [-2., -1., 0.], [0., 0., 0.]]])
        a = transform(p, m)
        self.assertEqual(a[0, 0].tolist(), [1., 5., 0.])
        self.assertTrue(torch.equal(transform(a, m, True), p))
        valid = torch.arange(1280)[None] == 2
        for _ in range(2):
            r = representatives(p, torch.tensor([[True, True, False]]), torch.full((1, 3), 2),
                                torch.zeros(1, 1280, 3), valid)
            self.assertTrue(torch.equal(r[:, 2], p[:, 0]) and not r[~valid].any())

    def test_need(self):
        w = original.local_world(2)
        g = torch.tensor([[[20., 0., 1.5]]])
        def check():
            v = evidence(visibility(*project(g, w['ego2cam'], w['K']), w))
            return need_weight(v, continuous_occlusion(w, g)).item(), v
        _, v = check()
        support = support_weight(v, True).item()
        w['D_shell'].fill_(30.)
        free = check()[0]
        w['D_shell'][:, 0] = 10.
        conflict = check()[0]
        w['V_ray'][:, 1] = False
        hidden = check()[0]
        self.assertTrue(max(free, conflict) < .001 and hidden > .99 and support > .8)
        from .geometry import flat_shell
        w['D_shell'][:] = flat_shell()
        w['V_ray'][:, 0] = w['D_shell'][:, 0, 0] > .5
        g[0, 0] = torch.tensor([31.99, 0., 0.])
        flat, v = check()
        self.assertLess(flat, .05)
        self.assertAlmostEqual(v[..., 3].item(), .779, delta=.01)
        RESULT.update(free=free, hidden=hidden, conflict=conflict, flat=flat, stale_weight=hidden*support*.60653)

    @torch.no_grad()
    def test_equivalence(self):
        single = original.activate(base.build(CFG)).eval()
        net, x = activate(build(CFG)), sample()
        net.load_state_dict(single.state_dict(), strict=False)
        ref = single(**{k:x[k] for k in (*FIELDS, 'ego_status', 'command')})
        for enabled in [False, True]:
            net.switch(enabled, enabled, enabled)
            y = net(**dict(x, history_valid=torch.zeros_like(x['history_valid'])))
            for k in ('poses', 'candidates', 'selected', 'z_safe', 'z_im', 'score'):
                self.assertTrue(torch.equal(ref[k], y[k]), k)
        x['history_valid'][:, 0] = False
        a = net(**x)
        net.switch(True, True, False)
        b = net(**x)
        for k in ('candidates', 'z_im'):
            self.assertTrue(torch.equal(a[k], b[k]))
        self.assertTrue(torch.equal(a['z_safe'][..., 1:], b['z_safe'][..., 1:]))
        self.assertFalse(torch.equal(a['z_safe'][..., 0], b['z_safe'][..., 0]))
        other = net(**dict(x, command=x['command'].roll(1, 1)))
        self.assertTrue(torch.equal(other['z_safe'], b['z_safe']))
        x['history_depth_shell'].fill_(30.)
        self.assertFalse(torch.equal(b['candidates'], net(**x)['candidates']))

    @torch.no_grad()
    def test_reuse_and_chunks(self):
        net, x = activate(build(CFG)), sample()
        x['history_index'][0, 0] = 0
        w = net.build_world(x)
        current = net.encoder(**{k:x[k] for k in FIELDS}, rope=net.rope)
        h, _ = net.history(current, x, x['history_index'])
        self.assertTrue(torch.equal(h['S_world'][0], current['S_world'][0]))
        full = net.temporal(current, h, x['ego_to_current'][:, :3], x['age'], x['history_valid'],
                            net.rope, True, {}, chunk=1280)
        torch.testing.assert_close(w['S_world'], full)
        state = net.bike(net.z0[None, :9], x['ego_status'][:, 0])
        args = (w, state, net.probe, net.scorer.footprint)
        torch.testing.assert_close(net.road_history_head(*args), net.road_history_head(*args, chunk=1260))
        a = net.score(w, state, x['ego_status'], x['command'])
        b = net.score(w, state, x['ego_status'], x['command'])
        self.assertTrue(torch.equal(a['score'], b['score']) and a['score'].shape == (1, 9))

    def test_grad(self):
        x, y, net = sample(), original.labels(), build(CFG).eval()
        x['history_dp_coarse'].requires_grad_()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        def run():
            opt.zero_grad(set_to_none=True)
            pred, raw, _ = training_forward(net, x, y, CFG)
            raw['scorer'].backward()
            self.assertFalse(any(p.grad is not None for p in net.planner.parameters()))
            self.assertIsNone(x['history_dp_coarse'].grad)
            self.assertGreater(min(original.gradients(m) for m in
                (net.encoder, net.temporal.out, net.road_history_head.out)), 0.)
            return [p.grad.clone() for p in net.parameters() if p.grad is not None]
        run()
        opt.step()
        a = run()
        opt.step()
        a, b = run(), run()
        self.assertTrue(all(torch.equal(i, j) for i, j in zip(a, b, strict=True)))
        norms = [original.gradients(m) for m in (net.temporal.pose, net.temporal.ray, net.road_history_head.mix)]
        self.assertGreater(min(norms), 0.)
        RESULT['scorer_gradients'] = norms
        net.train()
        x['keep_history'].zero_()
        net.zero_grad()
        training_forward(net, x, y, CFG)[2].backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_resume(self):
        for scores, stop in [([.8, .7], False), ([.8, .7, .6], True), ([.8, .7, .7, .6], False),
                             ([.8, .7, .75, .74], False)]:
            self.assertEqual(early_stop([dict(val_score=s) for s in scores]), stop)
        state = torch.get_rng_state()
        g = torch.Generator().manual_seed(4)
        seq = [keep_history(8, g) for _ in range(100)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        g.manual_seed(4)
        self.assertTrue(all(torch.equal(a, keep_history(8, g)) for a in seq))


if __name__ == '__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c)
                               for c in (original.Structure, Temporal))
    names = [t.id() for group in suite for t in group]
    # Redirect only the test fixture's label reader to the SHA-identical 5090 SQLite copy.
    v4 = original.V4Dataset
    with patch.object(original, 'V4Dataset', lambda cfg, split: v4(dict(cfg, index=CFG['index']), split)):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = result.wasSuccessful() and not result.skipped and result.testsRun == len(names) == 16
    save(WORK/'units.json', dict(tests=names, passed=passed, results={**original.RESULT, **RESULT}, sources=sources()))
    if not passed:
        raise SystemExit(1)
