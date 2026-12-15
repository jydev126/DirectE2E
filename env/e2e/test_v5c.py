"""Server CPU regressions. Only a complete, unfiltered pass can authorize the gate."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from env.e2e import build_v5b_cache as cache
from env.e2e.v5c_common import (cache_binding, CONFIG, WORK, audit, config, epoch_indices, gate_indices,
                                 planner_type, precision, read, save, sha, source_hashes)
from env.e2e.v5c_train import build, gate_decision, make_optimizer, planner_attention, rate

CFG = config()
V4 = read(CFG['v4_config'])
Head = planner_type()
from directe2e_heads.v3_sampling import DeterministicSampling
from directe2e_heads.scene_latent_v5c_head import PerspectiveShellSampler, SceneLatentEncoder
from directe2e_heads.perspective_shell_v5b_head import PerspectiveShellSampler as OldSampler

RESULTS = {}
NAMES = []


def rig():
    pose = torch.tensor([[0., -1., 0., 0.], [0., 0., -1., 1.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    k = torch.tensor([[800., 0., 959.5], [0., 800., 539.5], [0., 0., 1.]])
    return pose.repeat(1, 8, 1, 1), k.repeat(1, 8, 1, 1)


def inputs():
    extr, k = rig()
    return dict(ego_status=torch.tensor([[8., 0., .1, 0.]]), command=torch.tensor([[0., 1., 0., 0.]]),
                dino_feat=torch.randn(1, 8, 16, 28, 384).half(),
                dp_feat=torch.randn(1, 8, 16, 28, 384).half(),
                depth_shell=torch.full((1, 8, 64, 112), 15., dtype=torch.float16),
                ego_xyz=(torch.randn(1, 8, 16, 28, 3)*8).half(),
                valid_mask=torch.rand(1, 8, 16, 28) > .3, ego2cam=extr, K=k)


def activate(module):
    rng = torch.Generator().manual_seed(2026)
    with torch.no_grad():
        for layer in [l.control for l in module.layers] + [module.sampler.geo_proj[-1],
                                                           module.sampler.geo_proj_ground[-1]]:
            layer.weight.normal_(0., .012, generator=rng)
            layer.bias.normal_(0., .012, generator=rng)
            if not layer.weight.count_nonzero() or not layer.bias.count_nonzero():
                raise AssertionError('Degenerate readout')
    return module.eval()


class V5CTests(unittest.TestCase):
    def setUp(self):
        precision()
        NAMES.append(self._testMethodName)

    def nonzero(self, x):
        self.assertIsNotNone(x)
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreater(x.norm().item(), 0.)

    def test_scene_anchors(self):
        encoder = SceneLatentEncoder()
        xyz = dict(encoder.named_buffers())['anchor_xyz']
        self.assertEqual(xyz.shape, (1, 456, 3))
        self.assertEqual(len(xyz[0].unique(dim=0)), 456)
        core = [[x, y, 0] for x in range(-14, 80, 4) for y in range(-30, 32, 4)]
        far = [[x, y, 0] for x in range(84, 152, 8) for y in range(-21, 24, 6)]
        self.assertEqual(xyz[0, :384].tolist(), core)
        self.assertEqual(xyz[0, 384:].tolist(), far)
        self.assertEqual(encoder.latent_init.shape, (1, 456, 256))
        self.assertAlmostEqual(encoder.latent_init.detach().std().item(), .02, delta=.0003)

    def test_invalid_scene(self):
        encoder = SceneLatentEncoder()
        raw = torch.randn(2, 27, 256, requires_grad=True)
        xyz = torch.randn(2, 27, 3)
        mask = torch.zeros(2, 27, dtype=torch.bool)
        mask[1, :9] = True
        cross = []
        for layer in encoder.layers:
            layer.camera_attn.register_forward_hook(lambda m, args, out: cross.append(out))
        scene = encoder(raw, xyz, mask)
        self.assertEqual(scene.shape, (2, 456, 256))
        self.assertTrue(scene.isfinite().all())
        self.assertEqual(len(cross), 2)
        for output in cross:
            self.assertFalse(output[0].any())
            self.nonzero(output[1])
        (grad,) = torch.autograd.grad(scene[..., 0].sum(), raw)
        self.assertFalse(grad[~mask].any())
        self.nonzero(grad[mask])

    @torch.no_grad()
    def test_cross_camera_exchange(self):
        encoder = SceneLatentEncoder()
        raw = torch.randn(1, 3584, 256)
        xyz = torch.randn(1, 3584, 3)
        mask = torch.ones(1, 3584, dtype=torch.bool)
        # Restrict the first camera's perturbation to forward slots after cross-attention.
        # A change at the rear slot in the first self-attention must then be inter-slot.
        front = encoder.anchor_xyz[..., :1] > 80.
        first = encoder.layers[0]
        first.camera_attn.register_forward_hook(lambda m, args, out: out * front)
        outputs = []
        first.self_attn.register_forward_hook(lambda m, args, out: outputs.append(out))
        reference = encoder(raw, xyz, mask)
        raw[:, :448].neg_()
        changed = encoder(raw, xyz, mask)
        self.nonzero(outputs[1][:, 0] - outputs[0][:, 0])
        self.nonzero(changed[:, 0] - reference[:, 0])

    @torch.no_grad()
    def test_relative_rope(self):
        layer = SceneLatentEncoder().layers[0].camera_attn
        self.assertEqual(layer.rope.dims, (14, 12, 6))
        q, k = torch.randn(1, 5, 256), torch.randn(1, 11, 256)
        a, b = torch.randn(1, 5, 3), torch.randn(1, 11, 3)
        ref = layer(q, k, a, b)
        for shift in torch.eye(3)*10.:
            torch.testing.assert_close(layer(q, k, a+shift, b+shift), ref, atol=3e-7, rtol=1e-5)
            self.assertGreater((layer(q, k, a, b+shift)-ref).abs().max(), 1e-4)

    def test_planner_interfaces(self):
        model = activate(build(CFG))
        calls = []
        for layer in [*model.layers, *model.scorer.blocks]:
            layer.cross.register_forward_pre_hook(lambda m, args: calls.append(args))
        with DeterministicSampling():
            model(**inputs())
        self.assertEqual(len(calls), 5)
        for query, kv, poses, xyz, valid in calls:
            self.assertEqual(kv.shape, (1, 456, 256))
            self.assertTrue(torch.equal(xyz, model.encoder.anchor_xyz))
            self.assertTrue(valid.all())
        q = query.detach().requires_grad_()
        p = poses.detach().requires_grad_()
        result = model.layers[0].cross(q, kv.detach(), p, xyz, valid)
        dq, dp = torch.autograd.grad(result.square().mean(), (q, p), allow_unused=True)
        self.nonzero(dq)
        self.assertIsNone(dp)

    def test_ground_visibility(self):
        sampler = PerspectiveShellSampler()
        extr, k = rig()
        extr[..., 1, 3] = 1.5
        xy = torch.tensor([[[30., 0.]]])
        maps = torch.randn(1, 8, 256, 16, 28)
        maps[:, 0] = 1.
        result = {}
        for depth, height in ((30, 0.), (26, .2), (15, .75), (10, 1.), (80, -2.5)):
            shell = torch.zeros(1, 8, 64, 112)
            shell[:, 0] = depth
            z = sampler.ground_height(xy, extr, torch.full((1, 8, 1), 30.), shell[:, :, 0, :1])
            self.assertAlmostEqual(z[0, 0, 0].item(), height, delta=1e-5)
            feature, geo = sampler.aggregate(xy, maps, shell, extr, k)
            seen, hit, occ, drop = geo[0, 0, 0].tolist()
            self.assertEqual(seen, 1.)
            self.assertAlmostEqual(hit, np.exp(-.5*(height/.45)**2), delta=1e-5)
            torch.testing.assert_close(feature[0, 0, 0], torch.full((256,), hit))
            result[depth] = dict(z=z[0, 0, 0].item(), hit=hit, occ=occ, drop=drop)
        self.assertGreater(result[30]['hit'], .99)
        self.assertGreater(result[26]['hit'], .85)
        hit, occ = result[15]['hit'], result[15]['occ']
        # Only one camera is valid, so undo the direct-hit veto to check its raw probability.
        result[15]['p_occ'] = occ/(1.-hit)
        self.assertAlmostEqual(hit, .24935, delta=1e-4)
        self.assertAlmostEqual(result[15]['p_occ'], .79139, delta=1e-4)
        self.assertAlmostEqual(occ, .59406, delta=1e-4)
        self.assertGreater(occ, .55)
        self.assertLess(hit, .26)
        self.assertGreater(result[10]['occ'], .80)
        self.assertLess(result[10]['hit'], .10)
        self.assertLess(result[80]['hit'], .01)
        self.assertGreater(result[80]['drop'], .99)
        RESULTS['ground'] = result

    def test_ground_consensus_and_grid_gradient(self):
        model = PerspectiveShellSampler()
        extr, k = rig()
        shell = torch.zeros(1, 8, 64, 112)
        shell[:, 0], shell[:, 1], shell[:, 2] = 30., 10., 80.
        maps = torch.randn(1, 8, 256, 16, 28, requires_grad=True)
        xy = torch.tensor([[[30., .31]]], requires_grad=True)
        with DeterministicSampling():
            feature, geo = model.aggregate(xy, maps, shell.requires_grad_(), extr, k)
            torch.testing.assert_close(geo[0, 0, 0], torch.tensor([1., 1., 0., 0.]))
            loss = feature[0, 0, 0].square().mean()
        dx, dm, ds = torch.autograd.grad(loss, (xy, maps, shell), allow_unused=True)
        self.nonzero(dx[..., 1])
        self.nonzero(dm)
        self.assertIsNone(ds)

    def test_obstacle_matches_v5b(self):
        extr, k = rig()
        maps = torch.randn(1, 8, 256, 16, 28)
        shell = torch.rand(1, 8, 64, 112)*60.
        xy = torch.rand(1, 120, 2)*torch.tensor([60., 20.])-torch.tensor([0., 10.])
        a = PerspectiveShellSampler().aggregate(xy, maps, shell, extr, k)
        b = OldSampler().aggregate(xy, maps, shell, extr, k)
        for new, original in zip(a, b):
            self.assertTrue(torch.equal(new[..., 1, :], original[..., 1, :]))

    def project_at(self, u, v):
        extr, k = rig()
        k[..., 0, 2], k[..., 1, 2] = u, v
        extr[..., 1, 3] = 0.
        grid, _, _ = PerspectiveShellSampler.project(torch.tensor([[[10., 0.]]], dtype=torch.double),
                                                    extr.double(), k.double())
        point = grid[:, :1, :1, 0]
        sampled = F.grid_sample(torch.ones(1, 1, 16, 28, dtype=torch.double), point,
                                mode='bilinear', padding_mode='zeros', align_corners=False)
        return point.flatten(), sampled.item()

    def test_native_corners(self):
        for u, v in ((0., 0.), (1919., 1079.)):
            actual, value = self.project_at(u, v)
            np.testing.assert_allclose(actual, [2*(u+.5)/1920-1, 2*(v+.5)/1080-1], atol=1e-14, rtol=0)
            self.assertAlmostEqual(value, (.5+14/1920)*(.5+8/1080), places=13)

    def test_feature_centres(self):
        for u, v in ((1920/56-.5, 33.25), (1920-1920/56-.5, 1045.75)):
            _, value = self.project_at(u, v)
            self.assertAlmostEqual(value, 1., places=6)

    def sample(self, d, depths, y=0.):
        model = activate(build(CFG))
        extr, k = rig()
        shell = torch.tensor(depths+[0.]*(8-len(depths))).view(1, 8, 1, 1).expand(-1, -1, 64, 112)
        maps = torch.randn(1, 8, 256, 16, 28)
        feature, state = model.sampler.aggregate(torch.tensor([[[float(d), y]]]), maps, shell, extr, k)
        self.assertTrue(torch.isfinite(feature).all() and torch.isfinite(state).all())
        return feature[0, 0], state[0, 0], maps

    def test_free(self):
        f, s, _ = self.sample(15, [30.])
        self.assertTrue((s[1, 1] > .9).all() and (s[1, 2] < .05).all())
        self.assertLess(f[1].norm(), 1e-2)

    def test_surface(self):
        f, s, maps = self.sample(30, [30.])
        self.assertTrue((s[1, 2] > .99).all())
        for i, z in enumerate((0., .8)):
            y = 7.5+(1.-z)*800/30*16/1080
            ref = maps[0, 0, :, 7:9, 13:15].mean(-1)
            target = ref[:, 0]*(8-y)+ref[:, 1]*(y-7)
            self.assertGreater(F.cosine_similarity(f[i], target, dim=0), .999)
        self.assertGreater((f[0]-f[1]).norm(), 1.)

    def test_occluded(self):
        f, s, _ = self.sample(25, [15.])
        self.assertTrue((s[1, 3] > .9).all() and (s[1, 2] < .05).all())
        self.assertLess(f[1].norm(), 1e-2)

    def test_multiview(self):
        _, s, _ = self.sample(25, [15., 40.])
        self.assertTrue((s[1, 1] > .9).all() and (s[1, 3] < .1).all())

    def test_blind(self):
        for d, depths, y in ((10, [10.], 50.), (10, [], 0.), (-10, [10.], 0.), (10, [.5, 150.], 0.)):
            f, s, _ = self.sample(d, depths, y)
            self.assertFalse(s.any() or f.any())

    def test_nearest_edge(self):
        model = activate(build(CFG))
        extr, k = rig()
        x = torch.tensor([[[20., -.01], [20., .01]]])
        maps = torch.ones(1, 8, 256, 16, 28)
        shell = torch.full((1, 8, 64, 112), 30., requires_grad=True)
        with torch.no_grad():
            shell[..., :56] = 10.
        _, state = model.sampler.aggregate(x, maps, shell, extr, k)
        self.assertGreater(state[0, 0, 1, 1], .99)
        self.assertGreater(state[0, 1, 1, 3], .99)
        self.assertFalse(state.requires_grad)

    def test_deterministic_gradients(self):
        sampler = activate(build(CFG)).sampler
        extr, k = rig()
        maps = torch.randn(1, 8, 256, 16, 28, requires_grad=True)
        shell = torch.full((1, 8, 64, 112), 15., requires_grad=True)
        pts = torch.tensor([[[15.3, -.4], [15.5, .7]]], requires_grad=True)
        def trial():
            with DeterministicSampling():
                loss = sampler(pts, maps, shell, extr, k)[..., 0].sum()
            return torch.autograd.grad(loss, (pts, maps, *sampler.geo_proj.parameters(),
                                                 *sampler.geo_proj_ground.parameters(), shell),
                                       allow_unused=True)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        first = trial()
        self.assertIsNone(first[-1])
        self.nonzero(first[0][..., 1])  # lateral derivative must travel through the bilinear grid
        for a, b in zip(first[:-1], trial()[:-1]):
            self.nonzero(a)
            self.assertTrue(torch.equal(a, b))


    def test_scratch_initialization(self):
        from directe2e_heads.kinematic_bicycle import latent
        self.assertEqual(CFG['control_anchors'], V4['control_anchors'])
        with np.load(V4['control_anchors'], allow_pickle=False) as f:
            z0 = torch.from_numpy(f['z0'])
            self.assertTrue(torch.equal(z0, latent(torch.from_numpy(f['anchors']))))
        with patch('torch.load', side_effect=AssertionError('Checkpoint read')), \
             patch.object(torch.nn.Module, 'load_state_dict', side_effect=AssertionError('Weight copy')):
            torch.manual_seed(0)
            net = build(CFG)
            torch.manual_seed(0)
            native = Head(V4['energy'], z0)
        audit(net)
        self.assertTrue(torch.equal(net.z0, z0))
        self.assertFalse(net.z0.requires_grad)
        self.assertIn('z0', dict(net.named_buffers()))
        for key, value in native.state_dict().items():
            self.assertTrue(torch.equal(net.state_dict()[key], value), key)
        for layer in [l.control for l in net.layers]+[net.sampler.geo_proj[-1], net.sampler.geo_proj_ground[-1]]:
            self.assertFalse(layer.weight.any() or layer.bias.any())
        self.assertFalse(torch.equal(net.proposals.weight, build(CFG).proposals.weight))
        RESULTS.update(initialization='scratch', anchors_sha256=sha(V4['control_anchors']), z0_exact=True)

    def test_single_optimizer(self):
        net = build(CFG)
        opt = make_optimizer(net, CFG)
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(len(opt.param_groups), 1)
        group = opt.param_groups[0]
        self.assertEqual((group['lr'], group['weight_decay']), (1e-4, .01))
        self.assertCountEqual([id(p) for p in group['params']], [id(p) for p in net.parameters() if p.requires_grad])
        self.assertNotIn('backbone_lr', CFG)
        self.assertEqual((CFG['grad_clip'], CFG['warmup_steps'], CFG['ema_decay'], CFG['minimum_lr_ratio']),
                         (35., 1000, .999, .001))
        RESULTS.update(optimizer_groups=1, base_lr=group['lr'], parameter_tensors=len(group['params']))

    @torch.no_grad()
    def test_mask_and_command(self):
        net = activate(build(CFG))
        x = inputs()
        normal = net(**x)
        changed = net(**dict(x, command=x['command'].roll(1, -1)))
        for k in ('candidates', 'z_safe'):
            self.assertTrue(torch.equal(normal[k], changed[k]))
        delta = float((normal['z_im']-changed['z_im']).abs().max())
        self.assertGreater(delta, .01)
        RESULTS['command_im_delta'] = delta
        masked = dict(x, valid_mask=torch.zeros_like(x['valid_mask']))
        local = net(**masked)
        self.assertGreater((normal['candidates']-local['candidates']).abs().max(), 1e-4)
        blind = dict(masked, depth_shell=torch.zeros_like(x['depth_shell']))
        zero = net(**blind)
        self.assertGreater((local['candidates']-zero['candidates']).abs().max(), 1e-4)
        altered = net(**dict(blind, dino_feat=-x['dino_feat'], dp_feat=-x['dp_feat'], ego_xyz=-x['ego_xyz']))
        for key in ('score', 'candidates', 'z_safe'):
            self.assertTrue(torch.equal(zero[key], altered[key]))

    def test_scorer_gradient_cut(self):
        net = activate(build(CFG))
        maps = []
        def capture(module, args, output):
            maps.append(output)
        net.vis_proj.register_forward_hook(capture)
        with DeterministicSampling():
            out = net(**inputs())
            loss = out['z_safe'].square().mean()
        cut = [out['candidates'], *[p for layer in net.layers for p in layer.control.parameters()]]
        live = [maps[0], net.encoder.latent_init, net.sampler.geo_proj_ground[-1].weight, net.sampler.geo_proj[-1].weight, net.sampler.fuse_z[0].weight,
                net.vis_proj.dp_ln.weight, net.vis_proj.dino_ln.weight]
        grads = torch.autograd.grad(loss, cut+live, allow_unused=True)
        for value in grads[:len(cut)]:
            self.assertIsNone(value)
        for value in grads[len(cut):]:
            self.nonzero(value)

    @torch.no_grad()
    def test_pytorch_selection(self):
        net = activate(build(CFG))
        args = inputs()
        output = net(**args)
        last = output['layers'][-1]
        jerk = torch.diff(last['a_knots'])/.5
        rate = torch.diff(last['kappa_knots'])/.5
        penalty = (F.relu(jerk.abs()-4.).square()+F.relu(rate.abs()-.15).square()).mean(-1)
        road, col, hw = F.logsigmoid(output['z_safe']).unbind(-1)
        score = 1.5*road+1.5*col+.5*hw-.02*penalty+.1*output['z_im'].log_softmax(-1)
        self.assertTrue(torch.equal(output['score'], score))
        self.assertEqual(output['candidates'].shape, (1, 64, 8, 3))
        self.assertTrue(torch.equal(output['poses'][0], output['candidates'][0, score.argmax()]))
        self.assertGreater(output['candidates'][0, :, -1, 0].std().item(), .1)
        RESULTS['pytorch'] = dict(version=str(torch.__version__), selection_verified=True)

    def test_gate_and_schedule(self):
        import ast
        src = Path('env/e2e/v4_train.py')
        module = ast.parse(src.read_text())
        module.body = [fn for fn in module.body if getattr(fn, 'name', None) in ('rate', 'epoch_indices')]
        namespace = dict(torch=torch, math=__import__('math'))
        exec(compile(module, str(src), 'exec'), namespace)
        for step in range(31920):
            self.assertEqual(rate(step, CFG), namespace['rate'](step, 31920, V4))
        for epoch in range(12):
            order = epoch_indices(epoch)
            self.assertEqual(len(set(order)), 85109)
            self.assertEqual(len(order), 2660*32)
            for rank in range(4):
                self.assertEqual(order[rank::4], namespace['epoch_indices'](85109, epoch, rank))
        self.assertEqual(len(set(gate_indices())), 3200)
        expected = read('work_dirs/navsim/v2a/physical_device_guard.json')
        peers = [dict(physical=i+4, uuid=expected['per_rank'][i]['uuid'], native_device_count=4,
                      nodes=expected['proof']['actual_device_nodes'], physical_guard=True,
                      sampling=dict(repeat=True, grid_grad=1., map_grad=1.), indices=gate_indices()[i::4],
                      peak_gib=84.9, modules_checked=1, cudnn_deterministic=True, deterministic=True, tf32_cudnn=True,
                      tf32_matmul=True, blind=dict(max_l2=.10001), reserved_gib=84.9, initialization='scratch',
                      initial_sha256='a'*64, anchors_sha256=CFG['anchors_sha256'], optimizer_groups=1, base_lr=1e-4)
                 for i in range(4)]
        rows = [dict(step=i+1, finite=True, total=2.-.01*i, attention_grad=1.,
                     sampler_grad=1., encoder_grad=1., projection_grad=1., **{'raw/'+k: 1. for k in CFG['loss_weights']})
                for i in range(100)]
        for i, row in enumerate(rows):
            row['raw/veh'] = [1., 1.03, 1.06, 1.1, 1.2][i//20]
        self.assertTrue(gate_decision(rows, peers)['passed'])
        for obj, key, value in ((peers[0], 'peak_gib', 85.), (peers[0]['blind'], 'max_l2', .1),
                                (peers[0], 'optimizer_groups', 2), (rows[22], 'sampler_grad', 0.),
                                (rows[31], 'attention_grad', 0.), (rows[0], 'encoder_grad', 0.),
                                (rows[1], 'projection_grad', 0.), (peers[0], 'indices', peers[1]['indices']),
                                (rows[99], 'raw/road', float('inf')), (rows[0], 'finite', False)):
            old = obj[key]
            obj[key] = value
            self.assertFalse(gate_decision(rows, peers)['passed'], key)
            obj[key] = old
        for i, row in enumerate(rows):
            row['total'] = [1., 1.03, 1.06, 1.1, .95][i//20]
        self.assertFalse(gate_decision(rows, peers)['passed'])

    def test_candidate_roundtrip(self):
        from env.e2e.v5c_val import pack_candidates, merge_shards
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            root = Path(temp)
            tokens = np.array([str(i) for i in range(9)])
            for rank in range(4):
                ids = np.arange(rank, len(tokens), 4)
                n = len(ids)
                poses = torch.randn(n, 64, 8, 3)
                scores = torch.full((n, 64), -2.0001)
                scores[:, 42] = -2.
                values = pack_candidates(dict(selected=scores.argmax(1), candidates=poses, poses=poses[:, 42],
                                              score=scores, z_im=torch.randn(n, 64), z_safe=torch.randn(n, 64, 3)))
                path = root/f'rank_{rank}.npz'
                np.savez_compressed(path, index=ids, tokens=tokens[ids], **values)
                save(path.with_suffix('.json'), dict(sha256=sha(path)))
            full = merge_shards(root, tokens)
            np.testing.assert_array_equal(full['selected'], 42)
            self.assertTrue((full['score'].argmax(1) != full['selected']).all())
            self.assertEqual(full['candidates'].dtype, np.float16)
            self.assertEqual(full['poses'].dtype, np.float32)
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                merge_shards(root, tokens)

    def test_navtest_reuse(self):
        from env.e2e.v5c_navtest import check_existing, identity
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root = Path(tmp)
            ckpt = root/'best.ckpt'
            ckpt.write_bytes(b'weights')
            lock = dict(sha256=sha(ckpt))
            save(root/'lock.json', lock)
            for i in range(4):
                path = root/f'rank_{i}.npz'
                path.write_bytes(b'shard')
                save(path.with_suffix('.json'), dict(sha256=sha(path), binding=identity(lock),
                                                      checkpoint_sha256=sha(ckpt)))
            check_existing(root, ckpt, lock)
            ckpt.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                check_existing(root, ckpt, lock)
            ckpt.write_bytes(b'weights')
            pred = root/'predictions.npz'
            pred.write_bytes(b'predictions')
            save(root/'frozen.json', dict(lock=lock, predictions_sha256=sha(pred)))
            check_existing(root, ckpt, lock)
            ckpt.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                check_existing(root, ckpt, lock)
            ckpt.write_bytes(b'weights')
            path.write_bytes(b'drift')
            with self.assertRaises(ValueError):
                check_existing(root, ckpt, lock)

    def test_real_training_step(self):
        from env.e2e.v5c_train import PackedDataset, training_forward
        from torch.utils.data import default_collate
        binding = cache_binding(CFG)
        dataset = PackedDataset(CFG, 'train')
        index = gate_indices()[0]
        record = dataset.records[index]
        path = cache.frame_path('train', record['token'])
        self.assertEqual(sha(path), record['sha256'])
        with patch.object(cache, 'load_frame', side_effect=AssertionError('Per-frame hashing')):
            x, y = default_collate([dataset[index]])
        self.assertEqual(y['index'].item(), index)
        model = build(CFG).train()
        pred, raw, loss = training_forward(model, x, y, CFG)
        self.assertEqual(set(raw), set(CFG['loss_weights']))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Native zero control readouts block generator attention at update one.
        self.nonzero(torch.stack([p.grad.norm() for p in planner_attention(model)]))
        for module in (model.encoder, model.vis_proj, model.sampler):
            self.nonzero(torch.stack([p.grad.norm() for p in module.parameters()]))
        RESULTS.update(cache=binding, first_index=index, cpu_loss=loss.item())

    def test_train_command_isolation(self):
        net = activate(build(CFG)).train()
        x = inputs()
        with DeterministicSampling():
            torch.manual_seed(7)
            a = net(**x)
            torch.manual_seed(7)
            b = net(**dict(x, command=x['command'].roll(1, -1)))
        for u, v in zip(a['layers'], b['layers'], strict=True):
            self.assertTrue(torch.equal(u['traj_8'], v['traj_8']))
        self.assertTrue(torch.equal(a['z_safe'], b['z_safe']))
        self.assertTrue(a['candidates'].requires_grad and b['z_safe'].requires_grad)

    def test_fixed_epochs_and_resume(self):
        from env.e2e.v5c_val import update_curve, restore_curve
        curve = []
        for i in range(1, 13):
            row = dict(epoch=i, step=i*2660, val_score=.95-i*.01)
            self.assertEqual(update_curve(curve, row), i == 1)
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            root = Path(temp)
            (root/'best.ckpt').write_bytes(b'best')
            state = dict(epoch=11, curve=curve[:-1], best_sha256=sha(root/'best.ckpt'))
            restore_curve(root, state)
            self.assertEqual(read(root/'curve.json'), curve[:-1])
            (root/'best.ckpt').write_bytes(b'drift')
            with self.assertRaises(ValueError):
                restore_curve(root, state)

    def test_release_sources(self):
        sources = source_hashes()
        for name in (CONFIG.name, 'build_v5b_cache.py', 'v5c_common.py', 'v5c_train.py', 'v5c_val.py', 'v5c_navtest.py',
                     'test_v5c.py', 'v5c_run.sh', 'v5c_accept.sh', 'scene_latent_v5c_head.py'):
            self.assertTrue(any(Path(k).name == name and sha(k) == v for k, v in sources.items()))


if __name__ == '__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Use CPU and keep assertions enabled')
    WORK.mkdir(parents=True, exist_ok=True)
    sources = source_hashes(CONFIG)
    run = unittest.main(exit=False)
    result = run.result
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    if sorted(NAMES) == sorted(unittest.defaultTestLoader.getTestCaseNames(V5CTests)):
        if source_hashes(CONFIG) != sources:
            raise RuntimeError('Sources changed during tests')
        save(WORK/'units.json', dict(passed=True, tests=result.testsRun, names=NAMES,
             sources=sources, **RESULTS))
        print(json.dumps(RESULTS), flush=True)
