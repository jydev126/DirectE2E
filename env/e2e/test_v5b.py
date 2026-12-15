"""Server CPU regressions. Only a complete, unfiltered pass can authorize the gate."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from env.e2e import build_v5b_cache as cache
from env.e2e.v5b_common import (CONFIG, WORK, audit, config, epoch_indices, gate_indices,
                                 planner_type, precision, read, save, sha, source_hashes)
from env.e2e.v5b_train import build, groups, gate_decision, rate

CFG = config()
V4 = read(CFG['v4_config'])
CKPT = Path(V4['work_dir'])/'train/epoch_8.pth'
Head = planner_type()
from directe2e_heads.v3_sampling import DeterministicSampling
from directe2e_heads.perspective_shell_v5b_head import PerspectiveShellSampler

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
        for layer in [l.control for l in module.layers] + [module.sampler.geo_proj[-1]]:
            layer.weight.normal_(0., .012, generator=rng)
            layer.bias.normal_(0., .012, generator=rng)
            if not layer.weight.count_nonzero() or not layer.bias.count_nonzero():
                raise AssertionError('Degenerate readout')
    return module.eval()


class V5BTests(unittest.TestCase):
    def setUp(self):
        precision()
        NAMES.append(self._testMethodName)

    def nonzero(self, x):
        self.assertIsNotNone(x)
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreater(x.norm().item(), 0.)

    def test_area_projection(self):
        for length, size, patches in ((1080, 16, 68), (1920, 28, 120)):
            w = cache.area_weights(length, size, patches)
            self.assertEqual(w.shape, (size, patches))
            self.assertTrue(torch.equal(w.sum(1), torch.ones(size, dtype=w.dtype)))
            for i in range(size):
                for j in range(patches):
                    a, b = max(j*16, i*length/size), min((j+1)*16, (i+1)*length/size)
                    self.assertAlmostEqual(w[i, j].item(), max(0., b-a)*size/length, places=13)
        h = cache.area_weights(1080, 16, 68)
        self.assertAlmostEqual(h[-1, -1].item()*67.5, 8.)
        self.assertEqual(h[:-1, -1].sum(), 0.)
        projection = cache.AreaProjection()
        src = torch.randn(68, 120, 384)
        self.assertTrue(torch.all(projection(torch.ones_like(src)) == 1.))
        ref = torch.einsum('ij,jkc,lk->ilc', projection.W_h, src.double(), projection.W_w)
        torch.testing.assert_close(projection(src).double(), ref, rtol=0., atol=2e-7)

    def test_shell_medians(self):
        dense = np.broadcast_to(np.arange(1920, dtype='f'), (8, 1080, 1920)).copy()
        dense[0, 0, 0] = 50000
        dense[7, :, :] = np.inf
        shell = cache.median_shell(dense)
        self.assertEqual(shell.shape, (8, 64, 112))
        np.testing.assert_array_equal(shell[1, 0], (cache.X[1:]+cache.X[:-1]-1)/2)
        self.assertEqual(shell[0, 0, 0], shell[1, 0, 0])
        self.assertFalse(shell[7].any())
        self.assertEqual(sum(np.diff(cache.Y)), 1080)
        self.assertEqual(sum(np.diff(cache.X)), 1920)

    def test_subcell_ray_and_bounds(self):
        shell = np.zeros((8, 64, 112), np.float32)
        shell[:, 0, :3] = [1., 2., 3.]
        shell[:, 3, 3] = 4.
        shell[:, 2, 3] = 5.
        shell[:, 4, :3] = [1., 3., 2.]
        k = np.tile(np.diag([100., 100., 1.]), (8, 1, 1))
        poses = np.tile(np.eye(4), (8, 1, 1))
        poses[:, 2, 3] = [0., -6., -6.001, .5, .501, 0., 0., 0.]
        poses[5, 0, 3], poses[6, 0, 3], poses[7, 1, 3] = -50., 150., 60.
        xyz, mask = cache.global_points(shell, k, poses)
        np.testing.assert_array_equal(mask[:, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
        expected = [(a[3]+a[4]-1)*.5*.04 for a in (cache.X, cache.Y)]
        np.testing.assert_array_equal(xyz[0, 0, 0], np.float16([*expected, 4.]))
        self.assertEqual(xyz[0, 1, 0, 2], 3.)
        self.assertFalse(xyz[~mask].any())
        self.assertFalse(mask[:, 2:].any())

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
        model = activate(Head(V4['energy']))
        extr, k = rig()
        shell = torch.tensor(depths+[0.]*(8-len(depths))).view(1, 8, 1, 1).expand(-1, -1, 64, 112)
        maps = torch.randn(1, 8, 256, 16, 28)
        feature, state = model.sampler.aggregate(torch.tensor([[[float(d), y]]]), maps, shell, extr, k)
        self.assertTrue(torch.isfinite(feature).all() and torch.isfinite(state).all())
        return feature[0, 0], state[0, 0], maps

    def test_free(self):
        f, s, _ = self.sample(15, [30.])
        self.assertTrue((s[:, 1] > .9).all() and (s[:, 2] < .05).all())
        self.assertLess(f.norm(), 1e-2)

    def test_surface(self):
        f, s, maps = self.sample(30, [30.])
        self.assertTrue((s[:, 2] > .99).all())
        for i, z in enumerate((0., .8)):
            y = 7.5+(1.-z)*800/30*16/1080
            ref = maps[0, 0, :, 7:9, 13:15].mean(-1)
            target = ref[:, 0]*(8-y)+ref[:, 1]*(y-7)
            self.assertGreater(F.cosine_similarity(f[i], target, dim=0), .999)
        self.assertGreater((f[0]-f[1]).norm(), 1.)

    def test_occluded(self):
        f, s, _ = self.sample(25, [15.])
        self.assertTrue((s[:, 3] > .9).all() and (s[:, 2] < .05).all())
        self.assertLess(f.norm(), 1e-2)

    def test_multiview(self):
        _, s, _ = self.sample(25, [15., 40.])
        self.assertTrue((s[:, 1] > .9).all() and (s[:, 3] < .1).all())

    def test_blind(self):
        for d, depths, y in ((10, [10.], 50.), (10, [], 0.), (-10, [10.], 0.), (10, [.5, 150.], 0.)):
            f, s, _ = self.sample(d, depths, y)
            self.assertFalse(s.any() or f.any())

    def test_nearest_edge(self):
        model = activate(Head(V4['energy']))
        extr, k = rig()
        x = torch.tensor([[[20., -.01], [20., .01]]])
        maps = torch.ones(1, 8, 256, 16, 28)
        shell = torch.full((1, 8, 64, 112), 30., requires_grad=True)
        with torch.no_grad():
            shell[..., :56] = 10.
        _, state = model.sampler.aggregate(x, maps, shell, extr, k)
        self.assertGreater(state[0, 0, 0, 1], .99)
        self.assertGreater(state[0, 1, 0, 3], .99)
        self.assertFalse(state.requires_grad)

    def test_deterministic_gradients(self):
        sampler = activate(Head(V4['energy'])).sampler
        extr, k = rig()
        maps = torch.randn(1, 8, 256, 16, 28, requires_grad=True)
        shell = torch.full((1, 8, 64, 112), 15., requires_grad=True)
        pts = torch.tensor([[[15.3, -.4], [15.5, .7]]], requires_grad=True)
        def trial():
            with DeterministicSampling():
                loss = sampler(pts, maps, shell, extr, k)[..., 0].sum()
            return torch.autograd.grad(loss, (pts, maps, *sampler.geo_proj.parameters(), shell),
                                       allow_unused=True)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        first = trial()
        self.assertIsNone(first[-1])
        self.nonzero(first[0][..., 1])  # lateral derivative must travel through the bilinear grid
        for a, b in zip(first[:-1], trial()[:-1]):
            self.nonzero(a)
            self.assertTrue(torch.equal(a, b))


    def test_inheritance(self):
        net = build(CFG, CKPT)
        audit(net)
        src = torch.load(CKPT, map_location='cpu', weights_only=False, mmap=True)['ema']
        shared = [k for k in net.state_dict() if not k.startswith(('vis_proj.', 'sampler.'))]
        self.assertEqual(len(shared), 233)
        for key in shared:
            self.assertTrue(torch.equal(net.state_dict()[key], src['planner_head.'+key]), key)
        self.assertTrue(net.z0.any())
        self.assertFalse(net.sampler.geo_proj[-1].weight.any() or net.sampler.geo_proj[-1].bias.any())
        a, b = groups(net)
        self.assertEqual(len(b), 205)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a) | set(b), set(net.parameters()))
        self.assertTrue(set(net.scorer.global_embed.parameters()) <= set(a))
        self.assertTrue(set(net.layers[0].control.parameters()) <= set(b))
        self.assertEqual(len([k for k in net.state_dict() if '.cross.' in k]), 20)

    @torch.no_grad()
    def test_mask_and_command(self):
        net = activate(Head(V4['energy']))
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
        net = activate(Head(V4['energy']))
        maps = []
        def capture(module, args, output):
            maps.append(output)
        net.vis_proj.register_forward_hook(capture)
        with DeterministicSampling():
            out = net(**inputs())
            loss = out['z_safe'].square().mean()
        cut = [out['candidates'], *[p for layer in net.layers for p in layer.control.parameters()]]
        live = [maps[0], net.sampler.geo_proj[-1].weight, net.sampler.fuse_z[0].weight,
                net.vis_proj.dp_ln.weight, net.vis_proj.dino_ln.weight]
        grads = torch.autograd.grad(loss, cut+live, allow_unused=True)
        for value in grads[:len(cut)]:
            self.assertIsNone(value)
        for value in grads[len(cut):]:
            self.nonzero(value)

    @torch.no_grad()
    def test_real_cache_online(self):
        ds = cache.NavtrainDataset(CFG['index'], os.environ['OPENSCENE_DATA_ROOT'], 'train')
        token, history, _ = ds.record(gate_indices()[0])
        teacher = cache.FrozenDualTeacherExtractor(CFG['teachers'], torch.device('cpu'))
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        def extract():
            return next(cache.extract_frames(teacher, ds.blobs, [history[-1]]))
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path = Path(tmp)/(token+'.npz')
            digest = cache.write_frame(path, extract())
            offline = cache.load_frame(path, digest)
            online = extract()
            errors = {k: float(np.abs(offline[k].astype(float)-online[k]).max()) for k in offline}
            self.assertLess(max(errors.values()), 1e-3)
            RESULTS.update(teacher_max_error=max(errors.values()), teacher_errors=errors, token=token,
                           kept=int(online['valid_mask'].sum()))
            with self.assertRaises(ValueError):
                cache.load_frame(path, '0'*64)
            with self.assertRaises(ValueError):
                cache.validate(dict(online, dp_feat=online['dp_feat'].astype('f')))
            with self.assertRaises(ValueError):
                cache.validate(dict(online, depth_shell=online['depth_shell'][:, ::2]))
        # Exercise the inherited PyTorch planner with the independently computed real inputs.
        net = activate(build(CFG, CKPT))
        frame = history[-1]
        def forward(packed):
            return net(torch.tensor(frame['ego_dynamic_state'], dtype=torch.float32)[None],
                       torch.tensor(frame['driving_command'], dtype=torch.float32)[None],
                       **{k: torch.from_numpy(v)[None] for k, v in packed.items()})
        a, b = forward(offline), forward(online)
        for name in ('poses', 'candidates', 'score', 'z_safe', 'z_im', 'selected'):
            self.assertTrue(torch.isfinite(a[name]).all() and torch.equal(a[name], b[name]))
        from depth_pro_2.model import to_normalized_tensor
        rgb, k, poses = cache.images(ds.blobs, history[-1])
        im = to_normalized_tensor(rgb[0], teacher.device)
        native = teacher.depth.infer(im, f_px=float(k[0, 0, 0]))['depth']
        _, actual = teacher.depth_one(im, k[0, 0, 0])
        self.assertTrue(torch.equal(native, actual))
        np.testing.assert_array_equal(offline['ego2cam'], np.linalg.inv(poses).astype('f'))
        np.testing.assert_array_equal(offline['K'], k.astype('f'))

    @torch.no_grad()
    def test_pytorch_selection(self):
        net = activate(build(CFG, CKPT))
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

    def test_raw_log_join(self):
        result = cache.audit_raw(CFG)
        self.assertEqual(result['frames'], 103288)
        self.assertEqual(result['cameras'], 826304)
        self.assertEqual(len(result['raw']), 1192)
        self.assertEqual(cache.cache_identity(CFG)['raw_audit'], sha(WORK/'raw_audit.json'))
        with self.assertRaises(ValueError):
            cache.check_raw(dict(lidar2ego=np.zeros((4, 4)), cams=dict.fromkeys(cache.CAMERAS)))
        with self.assertRaises(ValueError):
            cache.check_raw(dict(lidar2ego=np.eye(4), cams={}))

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
                      peak_gib=84.9, modules_checked=1, deterministic=True, tf32_cudnn=True,
                      tf32_matmul=True, blind=dict(max_abs_xy=.10001)) for i in range(4)]
        rows = [dict(step=i+1, finite=True, ratio=.05 if i%2 else 5., attention_grad=1.,
                     sampler_grad=1., projection_grad=1., **{'raw/'+k: 1. for k in CFG['loss_weights']})
                for i in range(100)]
        self.assertTrue(gate_decision(rows, peers)['passed'])
        for obj, key, value in ((peers[0], 'peak_gib', 85.), (peers[0]['blind'], 'max_abs_xy', .1),
                                (rows[19], 'ratio', 5.001), (rows[22], 'sampler_grad', 0.),
                                (rows[31], 'attention_grad', 0.), (peers[0], 'indices', peers[1]['indices']),
                                (rows[99], 'raw/road', 2.01)):
            old = obj[key]
            obj[key] = value
            self.assertFalse(gate_decision(rows, peers)['passed'], key)
            obj[key] = old
        for i, row in enumerate(rows):
            row['raw/veh'] = [1., 1.03, 1.06, 1.1, 1.][i//20]
        self.assertFalse(gate_decision(rows, peers)['passed'])

    def test_candidate_roundtrip(self):
        from env.e2e.v5b_val import pack_candidates, merge_shards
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
        from env.e2e.v5b_navtest import check_existing, identity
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

    def test_early_stop_and_resume(self):
        from env.e2e.v5b_val import update_curve, restore_curve, save_checkpoint
        curve = []
        seq = [.87, .86, .86, .85, .88, .87999999, .86, .84]
        flags = [update_curve(curve, dict(epoch=i+1, val_score=s)) for i, s in enumerate(seq)]
        self.assertEqual([i for i, (better, _) in enumerate(flags, 1) if better], [1, 5])
        self.assertEqual([i for i, (_, stop) in enumerate(flags, 1) if stop], [8])
        self.assertEqual([r['drop_count'] for r in curve], [0, 1, 0, 1, 0, 1, 2, 3])
        with self.assertRaises(ValueError):
            update_curve(curve, dict(epoch=9, val_score=float('nan')))
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root = Path(tmp)
            layer = nn.Linear(2, 1)
            opt = torch.optim.AdamW(layer.parameters())
            x = torch.randn(4, 2)
            def step():
                opt.zero_grad(set_to_none=True)
                layer(x).square().mean().backward()
                opt.step()
                return layer.weight.detach().clone()
            step()
            save_checkpoint(root/'best.ckpt', dict(raw=layer.state_dict()))
            save_checkpoint(root/'last.ckpt', dict(raw=layer.state_dict(), optimizer=opt.state_dict(),
                            best_sha256=sha(root/'best.ckpt'), epoch=7, curve=curve[:-1]))
            ref = step()
            last = torch.load(root/'last.ckpt', map_location='cpu', weights_only=False)
            restore_curve(root, last)
            layer.load_state_dict(last['raw'])
            opt.load_state_dict(last['optimizer'])
            self.assertTrue(torch.equal(ref, step()))
            with self.assertRaises(ValueError):
                restore_curve(root, dict(last, curve=curve, epoch=8))

    def test_release_sources(self):
        sources = source_hashes()
        for name in ('build_v5b_cache.py', 'v5b_common.py', 'v5b_train.py', 'v5b_val.py', 'v5b_navtest.py',
                     'test_v5b.py', 'v5b_run.sh', 'v5b_accept.sh', 'perspective_shell_v5b_head.py'):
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
    if sorted(NAMES) == sorted(unittest.defaultTestLoader.getTestCaseNames(V5BTests)):
        if source_hashes(CONFIG) != sources:
            raise RuntimeError('Sources changed during tests')
        save(WORK/'units.json', dict(passed=True, tests=result.testsRun, names=NAMES,
             raw_audit=sha(WORK/'raw_audit.json'), sources=sources, **RESULTS))
        print(json.dumps(RESULTS), flush=True)
