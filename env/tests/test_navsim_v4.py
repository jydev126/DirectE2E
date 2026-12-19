"""V4 physical/numerical contracts, run with launch_v2a.sh before any DDP update."""
import argparse
import copy
import functools
import math
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from env.e2e.v3_data import read,save
from env.e2e.v4_data import V4Dataset
from env.e2e.v4_gate import KEYS,trend
from env.e2e.v4_runtime import setup,move,build,training_forward,DeterministicSampling
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.fbbev.planner_head import navsim_v4_planner_head as p
from mmdet3d.models.fbbev.planner_head.kinematic_bicycle import KinematicBicycle,latent,wrap
from mmdet3d.models.fbbev.planner_head.navsim_mmp_head import NavsimMMPHeadV2A

PROOF = {}


def scene():
    gt = torch.zeros(1,8,3)
    gt[...,0] = torch.arange(1,9)
    boxes = torch.tensor([4.,.7,4.,2.,.3]).expand(1,1,8,5).clone()
    ramp = (torch.arange(480)*.25-59.875+1.1)[:,None].expand(480,880)
    return dict(target=gt,sdf=ramp[None].clone(),has_valid_map=torch.ones(1,dtype=torch.bool),
                future_boxes=boxes,future_valid=torch.ones(1,1,8,dtype=torch.bool),
                pseudo=torch.zeros(1,6,8,2),pseudo_valid=torch.zeros(1,6,dtype=torch.bool),
                sample_weight=torch.ones(1))


def finite_nonzero(t):
    assert torch.isfinite(t).all() and t.norm()>0


@functools.lru_cache(maxsize=1)
def dataset():
    return V4Dataset(CFG,'train')


def controls():
    with np.load(CFG['control_anchors']) as a:
        return torch.from_numpy(a['anchors'])


def new_head():
    head = p.V4PlannerHead(NavsimMMPHeadV2A(torch.zeros(64,8,2)),controls(),CFG['energy'])
    return head.eval()


def perturb_readout(head):
    # At exactly zero residual weights the BEV Jacobian of generation is identically zero.
    # Test the first nonzero readout, without an optimizer step or a change to training.
    for layer in head.layers:
        torch.nn.init.normal_(layer.control.weight,std=.0005)


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_analytic(self):
        bike = KinematicBicycle()
        t = torch.arange(1,41)*.1
        x = latent(torch.tensor([[1.,0.],[0.,.05/.185]])[:,None,None].expand(2,1,8,2))
        pred = bike(x,torch.tensor([3.,2.]))
        out = pred['traj_40']
        line = (out[0,0,:,0]-(3.*t+.5*t*t)).abs().max()
        angle = t*.1
        truth = torch.stack((angle.sin()/.05,(1.-angle.cos())/.05),-1)
        arc = (out[1,0,:,:2]-truth).norm(dim=-1).max()
        PROOF['analytic'] = dict(line_m=float(line),arc_m=float(arc),speed_mps=2.,curvature=.05)
        self.assertLess(float(max(line,arc)),1e-4)
        self.assertTrue((out[0,0,:,1:]==0).all())
        torch.testing.assert_close(bike.W_interp.sum(-1),torch.ones(40))
        self.assertTrue((bike.W_interp[:5,0]==1).all())
        torch.testing.assert_close(bike.W_interp[5,:2],torch.tensor([.9,.1]))
        torch.testing.assert_close(bike.W_interp[-1,-2:],torch.tensor([.1,.9]))

    def test_bounds_and_stop(self):
        bike = KinematicBicycle()
        z = torch.tensor([-50.,50.])[None,:,None,None].expand(1,2,8,2)
        y = bike(z,torch.zeros(1))
        self.assertTrue((y['v']>=0).all() and (y['traj_40'][0,0]==0).all())
        self.assertTrue((y['a_knots']>-5).all() and (y['a_knots']<4).all() and (y['u_knots'].abs()<1).all())
        self.assertTrue((y['kappa'].abs()<=.185).all())
        torch.testing.assert_close(y['traj_20'],y['traj_40'][:,:,1::2])
        torch.testing.assert_close(y['traj_8'][...,:2],y['traj_40'][:,:,4::5,:2])

    def test_rk2_finite_differences(self):
        bike = KinematicBicycle()
        z = (torch.randn(1,1,8,2)*.08).requires_grad_()
        def fn(q):
            h = bike(q,torch.tensor([8.]))
            return (h['traj_40']*torch.tensor([.12,.65,.9])).sum(-1).mean()
        grad, = torch.autograd.grad(fn(z),z)
        steps = (torch.eye(16)*.002).reshape(16,1,1,8,2)
        num = torch.stack([(fn(z.detach()+h)-fn(z.detach()-h))/.004 for h in steps]).reshape_as(grad)
        PROOF['fd_max_abs'] = (grad-num).abs().amax((0,1,2)).tolist()
        torch.testing.assert_close(grad,num,atol=.0006,rtol=.005)

    def test_gt_zero_and_labels(self):
        y = scene()
        for offset in [0.,10.]:
            gt = scene()['target']
            gt[...,1] += offset
            y['target'] = gt
            layer = dict(traj_8=gt[:,None].clone().requires_grad_(),
                         traj_20=p.gt20(gt)[:,None].clone().requires_grad_())
            road,veh = p.potentials(layer,y,p.references(y))
            self.assertEqual(road.item(),0.)
            self.assertEqual(veh.item(),0.)
            grads = torch.autograd.grad(road+veh,tuple(layer.values()))
            self.assertTrue(all(torch.isfinite(v).all() for v in grads))
            safe = p.geometric_targets(layer,y,torch.zeros(1,4))
            if not offset:
                self.assertEqual(float(safe[...,0]),0.)
                self.assertEqual(float(safe[...,1]),0.)
            self.assertEqual(float(safe[...,1]),float(safe[...,2]))
        gt[...,2] = torch.tensor([3.,-3.1,-3.,-3.,-3.,-3.,-3.,-3.])
        self.assertGreater(float(p.gt20(gt)[0,3,2]),3.)

    def test_sdf_limits(self):
        labels = scene()
        labels['sdf'].fill_(2.)
        poses = torch.zeros(1,1,20,3)
        poses[...,0] = 60.
        d,ok = p.road_distance(poses,labels)
        torch.testing.assert_close(d,torch.full_like(d,2.-1.318203797))
        self.assertTrue(ok.all())
        poses[...,1] = 59.875
        self.assertTrue(p.road_distance(poses,labels)[1].all())
        poses[...,1] += .001
        self.assertFalse(p.road_distance(poses,labels)[1].any())
        labels['has_valid_map'].fill_(False)
        self.assertFalse(p.road_distance(poses.zero_(),labels)[1].any())

    def test_pair_road(self):
        z = torch.tensor([[3.,2.,1.],[1.,1.,1.],[1.,2.,3.]],requires_grad=True)
        y = torch.tensor([[1.,1.,0.],[1.,1.,1.],[1.,0.,0.]])
        loss = p.pair_loss(z,y)
        expected = F.softplus(torch.tensor([-2.,-1.,1.,2.])).mean()
        torch.testing.assert_close(loss,expected)
        grad, = torch.autograd.grad(loss,z)
        self.assertTrue((grad[1]==0).all() and (grad[0,:2]<0).all() and grad[0,2]>0)
        self.assertEqual(float(p.pair_loss(z.detach(),torch.ones_like(y))),0.)

    def test_initial_assignment(self):
        labels = scene()
        init = torch.zeros(1,64,8,3)
        init[0,3] = labels['target'][0]
        init[0,9] = init[0,3]+.1
        init[0,1] = init[0,3]+.2
        labels['pseudo'][0,0] = labels['target'][0,:,:2]
        labels['pseudo'][0,1] = init[0,1,:,:2]
        labels['pseudo_valid'][0,:2] = True
        w,j = p.match(init,labels)
        self.assertEqual(int(w),3)
        self.assertEqual(j[0,:2].tolist(),[9,1])

    def test_isolation_and_permutation(self):
        head = new_head()
        x = torch.randn(1,256,128,128,requires_grad=True)
        cmd = torch.eye(4)[:1]
        ego = torch.tensor([[5.,0.,0.,0.]])
        with torch.no_grad():
            first = head(x,ego,cmd)
            for l in first['layers']:
                self.assertTrue(torch.equal(l['poses'],first['traj_8_init']))
                torch.testing.assert_close(l['a_knots'][0],controls()[...,0],atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(l['u_knots'][0],controls()[...,1],atol=1e-6,rtol=1e-6)
        perturb_readout(head)
        changed = torch.eye(4)[1:2]
        PROOF['command'] = {}

        def check_command(mode,base,other):
            self.assertEqual(base['z_safe'].requires_grad,mode=='train')
            self.assertEqual(other['z_safe'].requires_grad,mode=='train')
            diffs = {}
            for i,(a,b) in enumerate(zip(base['layers'],other['layers'],strict=True)):
                for name in ('traj_40','traj_20','traj_8'):
                    diffs[f'layer_{i}_{name}'] = (a[name].detach()-b[name].detach()).abs().max().item()
            delta = (base['z_safe'].detach()-other['z_safe'].detach()).abs().amax((0,1))
            diffs.update(zip(('z_road','z_col','z_hw'),delta.tolist(),strict=True))
            im_delta = (base['z_im'].detach()-other['z_im'].detach()).abs().max().item()
            PROOF['command'][mode] = dict(max_abs_diff=diffs,im_delta=im_delta)
            for key,value in diffs.items():
                self.assertEqual(value,0.,(mode,key))
            # Positive control: the imitation head actually saw the command change.
            self.assertGreater(im_delta,0.,mode)

        head.eval()
        with torch.no_grad():
            pred = head(x,ego,cmd)
            check_command('eval',pred,head(x,ego,changed))
            perm = torch.randperm(64)
            shuffled = head(x,ego,cmd,perm)
            errors = {}
            for i,(a,c) in enumerate(zip(pred['layers'],shuffled['layers'],strict=True)):
                errors[f'layer_{i}'] = (a['traj_40'][:,perm]-c['traj_40']).abs().max().item()
                torch.testing.assert_close(a['traj_40'][:,perm],c['traj_40'],atol=3e-5,rtol=3e-5)
            for key in ('z_im','z_safe','score'):
                errors[key] = (pred[key][:,perm]-shuffled[key]).abs().max().item()
                torch.testing.assert_close(pred[key][:,perm],shuffled[key],atol=3e-5,rtol=3e-5)
            PROOF['permutation_max_abs_diff'] = errors
            last = pred['layers'][-1]
            logq = F.logsigmoid(pred['z_safe'])
            jerk = torch.diff(last['a_knots'],dim=-1)*2
            dk = torch.diff(last['kappa_knots'],dim=-1)*2
            penalty = (F.relu(jerk.abs()-4)**2+F.relu(dk.abs()-.15)**2).mean(-1)
            expected = (logq*torch.tensor([1.5,1.5,.5])).sum(-1)+.1*pred['z_im'].log_softmax(-1)-.02*penalty
            torch.testing.assert_close(pred['score'],expected)
        # This fixture runs on CPU. Replay identical dropout/noise and start both
        # forwards with the same BatchNorm buffers without mutating a live graph.
        head.train()
        twin = copy.deepcopy(head)
        with torch.random.fork_rng(devices=[]),torch.enable_grad(),DeterministicSampling():
            torch.random.default_generator.manual_seed(0)
            rng = torch.get_rng_state()
            pred = head(x,ego,cmd)
            torch.set_rng_state(rng)
            check_command('train',pred,twin(x,ego,changed))
            gen = p.generation_losses(pred,scene())
            rank = p.scorer_loss(pred,scene(),ego)
        last = pred['layers'][-1]
        zs = [l['z'] for l in pred['layers']]
        g = torch.autograd.grad(sum(gen.values()),[x,*zs],retain_graph=True)
        for grad in g:
            finite_nonzero(grad)
        grads = torch.autograd.grad(rank,[x,*zs,last['traj_8'],last['traj_20'],head.layers[-1].control.weight],
                                    allow_unused=True)
        finite_nonzero(grads[0])
        assert all(q is None for q in grads[1:])
        PROOF['gradients'] = dict(gen_bev=float(g[0].norm()),gen_z=[float(u.norm()) for u in g[1:]],
                                  scorer_bev=float(grads[0].norm()),scorer_z=0.,scorer_traj=0.)

    def test_real_direction(self):
        # Fixed real train rows, no choice based on gradients or outcomes.
        data = dataset()
        ids = np.random.default_rng(0).choice(len(data),32,replace=False).tolist()
        xs,ys = [],[]
        for i in ids:
            tok,h,gt = data.record(i)
            assert tok==data.tokens[i]
            xs.append(h[-1]['ego_dynamic_state'][0])
            ys.append(data.labels(i,torch.from_numpy(gt)))
        labels = default_collate(ys)
        vx = torch.tensor(xs,dtype=torch.float32)
        bike = KinematicBicycle()
        z0 = latent(controls())[None].expand(len(ids),-1,-1,-1)
        ref = p.references(labels)
        proof = dict(train_indices=ids,candidates=len(ids)*64)
        for j,key in enumerate(('road','veh')):
            def measure(z):
                layer = bike(z,vx)
                loss = p.potentials(layer,labels,ref)[j]
                if j==0:
                    d,ok = p.road_distance(layer['traj_20'].detach(),labels)
                else:
                    d,_,ok = p.vehicle_distance(layer['traj_8'].detach(),labels)
                    ok = ok.unsqueeze(-2).expand_as(d)
                return loss,d,ok
            z = z0.clone().requires_grad_()
            before,dist,ok = measure(z)
            grad, = torch.autograd.grad(before,z)
            finite_nonzero(grad)
            step = .001/grad.abs().max()
            after,new,valid = measure(z.detach()-grad*step)
            mask = ok & (dist<0.)
            assert mask.any() and valid[mask].all()
            dmin = dist.masked_fill(~ok,torch.inf).flatten(2).amin(-1)
            updated = new.masked_fill(~valid,torch.inf).flatten(2).amin(-1)
            hit = dmin<0
            record = dict(energy=[float(before.detach()),float(after)],violations=int(mask.sum()),
                original_points_mean=[float(dist[mask].double().mean()),float(new[mask].double().mean())],
                mean_min=[float(dmin[hit].double().mean()),float(updated[hit].double().mean())],
                gradient=float(grad.norm()),step=float(step))
            proof[key] = record
            PROOF['direction'] = proof
            self.assertLess(after.item(),before.item())
            for field in ('original_points_mean','mean_min'):
                self.assertGreater(record[field][1],record[field][0],record)

    def test_real_ppu(self):
        data = dataset()
        features,labels = move(default_collate([data[0],data[1]]),DEVICE)
        model = build(CFG,ARGS.nuimages).to(DEVICE).train()
        assert not hasattr(model,'aux_heads')
        out,raw,weighted = training_forward(model,model,features,labels,CFG)
        assert out['bev'].shape==(2,256,128,128)
        assert out['layers'][-1]['traj_40'].shape==(2,64,40,3)
        sum(weighted.values()).backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters() if t.requires_grad)
        PROOF.update(real_losses={k:v.item() for k,v in raw.items()},nodes=verify_device_nodes())

    def test_six_weight_linearity(self):
        model = build(CFG,ARGS.nuimages).eval().requires_grad_(False)
        perturb_readout(model.planner_head)
        bev = torch.randn(1,256,128,128,requires_grad=True)
        ego = torch.tensor([[3.,0.,0.,0.]])
        frozen = model.planner_head(bev,ego,torch.eye(4)[:1])
        frozen['bev'] = bev
        frozen['depth'] = torch.randn(1,1,118,2,2).softmax(2).requires_grad_()
        labels = dict(scene(),gt_depth=torch.full((1,1,2,2),8.5))
        proof = []
        for weights in (CFG['loss_weights'],dict(depth=.25,rec=2.,road=3.,veh=4.,smooth=.15,scorer=.5)):
            model.depth_net.loss_depth_weight = weights['depth']
            _,raw,weighted = training_forward(lambda *args,**kw:frozen,model,{'ego_status':ego},
                                                labels,dict(CFG,loss_weights=weights))
            self.assertEqual(tuple(raw),KEYS)
            coefs = torch.autograd.grad(sum(weighted.values()),tuple(raw.values()),retain_graph=True)
            torch.testing.assert_close(torch.stack(coefs),torch.tensor([weights[k] for k in KEYS]),atol=0.,rtol=0.)
            record = {}
            for k in KEYS:
                activation = frozen['depth' if k=='depth' else 'bev']
                g, = torch.autograd.grad(raw[k],activation,retain_graph=True)
                wg, = torch.autograd.grad(weighted[k],activation,retain_graph=True)
                finite_nonzero(g)
                expected = g*weights[k]
                rel = float((wg-expected).norm()/expected.norm())
                self.assertLess(rel,1e-5)
                record[k] = dict(raw=raw[k].item(),grad=float(g.norm()),weight=weights[k],relative_error=rel)
                if proof:
                    self.assertEqual(proof[0][k]['raw'],record[k]['raw'])
            proof.append(record)
        PROOF['weight_linearity'] = proof

    def test_trend(self):
        self.assertTrue(trend(np.repeat([1.,1.,1.,1.,1.04],20))['stable'])
        self.assertFalse(trend(np.repeat([1.,1.,1.,1.,1.06],20))['stable'])
        self.assertFalse(trend(np.repeat([1.,1.03,1.07,1.11,1.01],20))['stable'])

    def test_yaw_alignment(self):
        # Use real measured initial velocities. Check all 64 proposals, all 40 steps.
        # Velocity follows the midpoint tangent. The endpoint chord angle
        # includes half the signed yaw increment, even with perfect alignment.
        data = dataset()
        ids = np.random.default_rng(0).choice(len(data),512,replace=False).tolist()
        speeds = torch.tensor([data.record(i)[1][-1]['ego_dynamic_state'][0] for i in ids],dtype=torch.float32)
        bike = KinematicBicycle()
        z0 = latent(controls())[None].expand(len(ids),-1,-1,-1)
        state = bike(z0,speeds)
        path = state['traj_40']
        dp = torch.diff(path,dim=2,prepend=torch.zeros_like(path[:,:,:1]))
        angle = torch.atan2(dp[...,1],dp[...,0])
        valid = dp[...,:2].norm(dim=-1)>.1
        end = wrap(path[...,2]-angle).abs()
        half_turn = .5*state['yaw_rate']*.1
        mid = wrap(path[...,2]-half_turn-angle).abs()
        chord_error = (end-half_turn.abs()).abs()
        self.assertTrue(valid.any() and torch.isfinite(path).all())
        bad = valid & ((mid>=1e-4) | (chord_error>=1e-4))
        peak = end.masked_fill(~valid,0)
        i,k,t = map(int,np.unravel_index(int(peak.argmax()),peak.shape))
        PROOF['alignment'] = dict(n_frames=len(ids),modes=len(ids)*64,valid_steps=int(valid.sum()),
            bad_steps=int(bad.sum()),bad_modes=int(bad.any(2).sum()),bad_frames=int(bad.any((1,2)).sum()),
            endpoint_max=float(peak.max()),midpoint_max=float(mid[valid].max()),
            half_yaw_max=float(half_turn[valid].abs().max()),
            chord_error_max=float(chord_error[valid].max()),
            worst=dict(frame=ids[i],mode=k,step=t+1,vx=float(speeds[i]),yaw_rate=float(state['yaw_rate'][i,k,t]),
                       dx=float(dp[i,k,t,0]),dy=float(dp[i,k,t,1]),yaw=float(path[i,k,t,2])))
        self.assertLess(float(mid[valid].max()),1e-4,PROOF['alignment'])
        self.assertLess(float(chord_error[valid].max()),1e-4,PROOF['alignment'])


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


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('config','nuimages','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    ARGS = parser.parse_args()
    CFG = read(ARGS.config)
    DEVICE,PROOF['device'] = setup()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failures = [test.id() for test,_ in result.failures+result.errors]
    save(ARGS.out,dict(tests=result.testsRun,passed=result.wasSuccessful(),failures=failures,**PROOF))
    raise SystemExit(int(not result.wasSuccessful()))
