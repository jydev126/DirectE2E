"""Only an unfiltered, successful CPU run can release the V5-D device gate."""
import os
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from env.e2e.build_v5d_cache import area_project, coarse_weights, depth_statistics
from env.e2e.v4_data import V4Dataset
from env.e2e.v5b_train import training_forward
from env.e2e.v5d_common import (WORK, build, check_outputs, config, gate_indices, planner_type,
                                precision, read, save, sources)

planner_type()
from directe2e_heads.kinematic_bicycle import wrap
from directe2e_heads.surf_field_v5d_head import Footprint
from directe2e_heads.surface_field_v5d import (MetricRoPE, SurfaceAttention, FineProbe, native_grid,
    polar_bins, pool_surface, project, sample_visual, surface_geometry, visibility)
from directe2e_heads.v3_sampling import DeterministicSampling

CFG = config()
RESULT = {}


def rig(c=8):
    ext = torch.tensor([[0., -1., 0., 0.], [0., 0., -1., 1.5], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    k = torch.tensor([[960., 0., 959.5], [0., 960., 539.5], [0., 0., 1.]])
    return ext.repeat(1, c, 1, 1), k.repeat(1, c, 1, 1)


def inputs():
    ext, k = rig()
    return dict(ego_status=torch.tensor([[8., 0., .1, 0.]]), command=torch.eye(4)[:1],
                dino_fine=torch.randn(1, 8, 36, 64, 384).half(),
                dp_dpt_fine=torch.randn(1, 8, 36, 64, 64).half(),
                dp_coarse=torch.randn(1, 8, 18, 32, 384).half(),
                depth_shell=torch.full((1, 8, 2, 72, 128), 20., dtype=torch.float16), ego2cam=ext, K=k)


def labels():
    ds = V4Dataset(read(CFG['v4_config']), 'train')
    i = gate_indices()[0]
    token, _, target = ds.record(i)
    assert token == ds.tokens[i]
    return default_collate([ds.labels(i, torch.from_numpy(target))])


def activate(net):
    with torch.no_grad():
        for head in net.planner.control:
            head.weight.normal_(0., .002)
            head.bias.normal_(0., .002)
    return net


def local_world(c=2):
    ext, k = rig(c)
    shell = torch.full((1, c, 2, 72, 128), 20.)
    geo = surface_geometry(shell, ext, k)
    return dict(D_shell=shell, V_ray=geo['V_ray'], P_fine=geo['P_fine'], V_fine=geo['V_fine'],
                F_fine=torch.ones(1, c, 96, 36, 64), ego2cam=ext, K=k)


def gradients(module):
    return torch.stack([p.grad.norm() for p in module.parameters() if p.grad is not None]).norm().item()


class Structure(unittest.TestCase):
    def setUp(self):
        precision()

    def test_01_centres(self):
        ext, k = rig(1)
        shell = torch.full((1, 1, 2, 72, 128), 15.)
        geo = surface_geometry(shell, ext, k)
        ids = torch.tensor([[0, 0], [71, 0], [0, 127], [71, 127], [36, 64]])
        p = geo['P_fine'][0, 0, ids[:, 0], ids[:, 1]]
        _, _, grid, uv = project(p[None], ext, k)
        self.assertLess((uv[0, 0]-ids.flip(-1)).abs().max().item(), 1.e-6)
        expected = (ids.flip(-1)+.5)/torch.tensor([64., 36.])-1.
        self.assertLess((grid[0, 0]-expected).abs().max().item(), 1.e-6)
        xy = torch.tensor([[0., 0.], [63., 35.], [0., 35.], [63., 0.], [32., 18.]])
        native = xy*30.+14.5
        coord = native_grid(*native.unbind(-1))
        image = torch.ones(1, 1, 36, 64)
        sampled = F.grid_sample(image, coord[None, None], align_corners=False)
        self.assertLess((sampled-1.).abs().max().item(), 1.e-6)
        wh, ww = coarse_weights()
        self.assertLess((area_project(torch.ones(68, 120, 384), wh, ww)-1).abs().max().item(), 1.e-6)
        self.assertAlmostEqual(wh[-1, -1].item(), 8./60., places=6)
        shell.zero_()
        for n in range(1, 5):
            shell.zero_()
            for i in range(n):
                shell[:, :, :, i//2, i%2] = 10.+i
            geo = surface_geometry(shell, ext, k)
            self.assertEqual(geo['p'][0, 0, 0, 0, 0].item(), 10.+n//2)

    def test_02_pitch(self):
        distances = []
        for pitch in (-1.1, 0., 1.1):
            # Project known metric scene samples to the pitched camera, then reconstruct.
            theta = np.deg2rad(pitch)
            co, si = np.cos(theta), np.sin(theta)
            ext, k = rig(1)
            rot = torch.tensor([[1., 0., 0.], [0., co, si], [0., -si, co]], dtype=torch.float32)
            ext[0, 0, :3] = rot @ ext[0, 0, :3]
            xyz = torch.tensor([[[15., 0., 1.1], [60., 0., 0.], [104., 0., 0.], [105., 1., 0.]]])
            d, _, grid, _ = project(xyz, ext, k)
            self.assertTrue((grid.abs() < 1).all())
            pixels = (grid+1.)*torch.tensor([960., 540.])-.5
            cam = torch.cat(((pixels-k[:, :, None, :2, 2])/960., torch.ones_like(d[..., None])), -1)*d[..., None]
            p = (cam[0, 0]-ext[0, 0, :3, 3]) @ ext[0, 0, :3, :3]
            index = polar_bins(p).view(1, 1, 1, 4)
            self.assertNotEqual(int(index.flatten()[0]//640), int(index.flatten()[1]//640))
            self.assertNotEqual(int(index.flatten()[0]%640//32), int(index.flatten()[1]%640//32))
            center, valid, stats, mean = pool_surface(p[None], torch.tensor([[1.], [0.], [0.], [0.]]),
                                                     index, torch.ones_like(index, dtype=torch.bool))
            self.assertEqual(mean[:, :640].abs().max().item(), 0.)
            self.assertEqual(mean[:, 640:].sum().item(), 1.)
            self.assertTrue(stats.isfinite().all())
            distances.append(center[0, :640, 0].max().item())
        self.assertGreater(min(distances), 100.)
        RESULT['pitch_max_ground'] = distances

    def test_03_occlusion(self):
        depth = torch.full((1080, 1920), 30.)
        depth.view(72, 15, 128, 15)[..., :5] = 10.
        shell = depth_statistics(depth)
        self.assertEqual(shell[0].min().item(), 30.)
        self.assertEqual(shell[1].max().item(), 10.)
        w = local_world()
        w['D_shell'][0, 0] = shell
        w['V_ray'][:, 1] = False
        g = torch.tensor([[[20., 0., 1.5]]])
        def check():
            return visibility(*project(g, w['ego2cam'], w['K']), w)
        first = check()
        self.assertLess(first['free'].max().item(), 1.e-4)
        self.assertGreater(first['occ'].max().item(), .99)
        self.assertLess(first['conf'].item(), 1.e-4)
        w['D_shell'][0, 0] = 20.-3*1.6
        occluded = check()['conf'].item()
        self.assertLess(occluded, .02)
        w['K'][0, 1, 0, 2] = 1919.5
        w['V_ray'][:, 1] = True
        edge = check()['weight'][0, 1].item()
        self.assertGreater(edge, .9)
        self.assertTrue(FineProbe()(w, g).isfinite().all())
        RESULT.update(single_confidence=occluded, edge_weight=edge)

    def test_04_constant(self):
        w = local_world(1)
        w['V_fine'][..., 32:] = 0.
        w['F_fine'] *= w['V_fine']
        g = torch.tensor([[[20., 0., 1.5], [20., .15625, 1.5]]], requires_grad=True)
        with DeterministicSampling():
            grid = project(g, w['ego2cam'], w['K'])[2]
            f = sample_visual(w, grid, torch.ones_like(grid[..., 0]))
        self.assertTrue(torch.equal(f, torch.ones_like(f)))
        self.assertEqual(torch.autograd.grad(f.sum(), g)[0].abs().max().item(), 0.)

    def test_05_side_and_union(self):
        net = build(CFG)
        fp = net.scorer.footprint
        def response(side, curb):
            # Mirror the same signed clearance field at both heights.
            pts = fp.points(torch.zeros(1, 1, 1, 3))
            feature = F.relu(side*pts[..., 1]-curb).mean(-1, keepdim=True).expand(-1, -1, -1, -1, 64)
            return fp.sides(feature).reshape(4, 64)
        left, right = response(1, 1.10), response(-1, 1.10)
        self.assertTrue(torch.equal(left, right[[1, 0, 2, 3]]))
        self.assertGreater((left-response(1, 1.50)).max().item(), .04)
        self.assertGreater((fp.fuse(left.flatten())-fp.fuse(response(1, 1.50).flatten())).norm().item(), .01)
        state = net.bike(net.z0[None], torch.tensor([8.]))
        poses = state['traj_40'].index_select(2, net.scorer.union)
        self.assertEqual(poses.size(2), 24)
        self.assertTrue(torch.equal(poses.index_select(2, net.scorer.idx20), state['traj_20']))
        knots = poses.index_select(2, net.scorer.idx8)
        knots[..., 2] = wrap(knots[..., 2])
        self.assertTrue(torch.equal(knots, state['traj_8']))

    @torch.no_grad()
    def test_06_blind_command_seams(self):
        net, x = activate(build(CFG)).eval(), inputs()
        worlds = []
        hook = net.encoder.register_forward_hook(lambda m, a, out: worlds.append(out))
        outputs = [net(**dict(x, command=cmd[None])) for cmd in torch.eye(4)]
        for other, world in zip(outputs[1:], worlds[1:]):
            self.assertTrue(all(torch.equal(world[k], v) for k, v in worlds[0].items()))
            for key in ('candidates', 'z_safe'):
                self.assertTrue(torch.equal(other[key], outputs[0][key]))
        effect = max((p['z_im']-outputs[0]['z_im']).abs().max().item() for p in outputs[1:])
        self.assertGreater(effect, .01)
        x['depth_shell'].zero_()
        blind = net(**x)
        hook.remove()
        w = worlds[-1]
        self.assertTrue(check_outputs(blind))
        self.assertFalse(w['V_world'].any() or w['S_world'].any() or w['F_fine'].any())
        _, delta = net.scorer.reader(torch.randn(1, 3, 256), torch.randn(1, 3, 3), w['S_world'],
                                    w['P_world'], w['V_world'], net.rope, diagnostics=True)
        self.assertFalse(delta.any())
        short = {k: v[:, :7] for k, v in blind['layers'][-1].items()}
        self.assertEqual(net.score(w, short, x['ego_status'], x['command'])['z_safe'].shape, (1, 7, 3))
        w = local_world()
        w['K'][0, :, 0, 2] += torch.tensor([30., -30.])
        w['F_fine'][:, 1] = 2.
        q = torch.tensor([[[20., -.001, 1.5], [20., .001, 1.5], [-10., 0., 0.]]])
        out, f, vis = net.probe(w, q, diagnostics=True)
        self.assertTrue(out.isfinite().all() and not vis['has'][0, -1])
        self.assertNotEqual(vis['best'][0, 0].item(), vis['best'][0, 1].item())
        self.assertLess((f[:, 0]-f[:, 1]).abs().max().item(), .001)
        jump = (out[:, 0]-out[:, 1]).abs().max().item()
        self.assertLess(jump, 2.)
        RESULT.update(imitation_change=effect, seam_jump=jump)

    @torch.no_grad()
    def test_07_rope(self):
        rope, layer = MetricRoPE(), SurfaceAttention(cross=True)
        q, context = torch.randn(1, 17, 256), torch.randn(1, 1280, 256)
        g, p = torch.randn(1, 17, 3), torch.randn(1, 1280, 3)
        mask = torch.rand(1, 1280) > .3
        shift = torch.tensor([8., -4., .5])
        a = layer(q, g, context, p, mask, rope)
        b = layer(q, g+shift, context, p+shift, mask, rope)
        error = (a-b).abs().max().item()
        self.assertLess(error, 1.e-5)
        phase = rope.freq*torch.tensor([150.]*12+[6.5]*4)
        self.assertTrue((phase > 2.).all() and phase.shape == (8, 16))
        RESULT['translation_error'] = error

    def test_08_boundaries(self):
        x, y, net = inputs(), labels(), build(CFG).eval()
        self.assertTrue(all(not p.count_nonzero() for p in net.planner.control.parameters()))
        pred, raw, _ = training_forward(net, x, y, CFG)
        self.assertTrue(torch.equal(pred['candidates'], pred['traj_8_init']))
        sum(raw[k]*CFG['loss_weights'][k] for k in raw if k != 'scorer').backward()
        cold = [gradients(h) for h in net.planner.control]
        self.assertGreater(min(cold), 0.)
        del pred, raw
        net.zero_grad(set_to_none=True)
        activate(net)
        queries = []
        def keep(module, args):
            if args[1].requires_grad:
                queries.append(args[1])
        handle = net.probe.register_forward_pre_hook(keep)
        pred, raw, _ = training_forward(net, x, y, CFG)
        handle.remove()
        last = pred['layers'][-1]
        for t in last.values():
            if t.requires_grad:
                t.retain_grad()
        raw['scorer'].backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in net.planner.parameters()))
        self.assertTrue(all(t.grad is None for t in last.values()))
        shared = [gradients(m) for m in (net.encoder, net.probe, net.scorer.reader)]
        self.assertGreater(min(shared), 0.)
        loss = sum(raw[k]*CFG['loss_weights'][k] for k in raw if k != 'scorer')
        g = queries[-1]
        grad = torch.autograd.grad(loss, g, retain_graph=True)[0]
        z = pred['layers'][1]['z']
        gy = torch.autograd.grad(g[..., 1], z, grad[..., 1], retain_graph=True)[0].norm().item()
        modes = torch.autograd.grad(last['z'][:, 0].sum(), z, retain_graph=True)[0][:, 1:].norm().item()
        self.assertGreater(min(gy, modes), 0.)
        net.zero_grad(set_to_none=True)
        loss.backward()
        self.assertGreater(gradients(net.planner.reader), 0.)
        RESULT.update(cold=cold, shared=shared, lateral=gy, cross_mode=modes)

    def test_09_bitwise(self):
        x, y, net = inputs(), labels(), activate(build(CFG)).train()
        def run():
            torch.manual_seed(19)
            net.zero_grad(set_to_none=True)
            pred, raw, loss = training_forward(net, x, y, CFG)
            self.assertTrue(check_outputs(pred) and torch.isfinite(loss))
            loss.backward()
            grads = {k: p.grad.clone() for k, p in net.named_parameters()}
            self.assertTrue(all(g.isfinite().all() for g in grads.values()))
            return loss.item(), grads
        a, ga = run()
        b, gb = run()
        self.assertEqual(a, b)
        self.assertTrue(all(torch.equal(ga[k], gb[k]) for k in ga))
        RESULT.update(cpu_loss=a, tensors=len(ga), gradient_max_difference=0.)


if __name__ == '__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run with the CPU-only launcher')
    tests = unittest.defaultTestLoader.getTestCaseNames(Structure)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Structure))
    passed = result.wasSuccessful() and result.testsRun == len(tests) == 9 and not result.skipped
    save(WORK/'units.json', dict(tests=tests, passed=passed, results=RESULT, sources=sources()))
    print(RESULT)
    if not passed:
        raise SystemExit(1)
