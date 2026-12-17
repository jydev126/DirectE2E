"""Paired V4/V4-A tests and isolated single-update freezing tests on real records."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import default_collate

from env.e2e.v3_data import read, save, sha
from env.e2e.v4_data import V4Dataset
from env.e2e.v4_runtime import build as build_v4, setup, move, training_forward
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_runtime import AUTO, WORK, V4, config, build, sources, optimizer
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.navsim_planner_v4a import (
    DINOv3ConvNeXt, backward_bev, camera_params, project_points)


def shapes(out):
    if torch.is_tensor(out):
        assert torch.isfinite(out).all()
        return list(out.shape)
    if isinstance(out, dict):
        return {k: shapes(v) for k, v in out.items()}
    return [shapes(v) for v in out]


def paired_data(cfg):
    base, mixed = V4Dataset(cfg, 'train'), V4ADataset(cfg, 'train')
    indices = [42289, 719]
    x, y = default_collate([base[i] for i in indices])
    a, b = default_collate([mixed[i] for i in indices])
    for k in y:
        torch.testing.assert_close(y[k], b[k], atol=0, rtol=0, equal_nan=True)
    for k in x:
        ref = x[k][:, :, 1:] if k in ('images', 'intrinsics') else x[k]
        val = a[k][:, :, 1:] if k == 'intrinsics' else a[k]
        assert torch.equal(ref, val), k
    assert a['front'].shape == (2, 4, 1, 3, 512, 1408)
    assert a['images'].shape == (2, 4, 7, 3, 256, 704)
    # Test the production backward projector, from the same ego points in both rigs.
    points = torch.cartesian_prod(torch.arange(3., 60., 2.), torch.arange(-15., 16.), torch.arange(-2., 5.))
    pose = x['camera_to_ego'][:, :, :1].flatten(0, 1).double()
    k1, k2 = [v['intrinsics'][:, :, :1].flatten(0, 1).double() for v in (x, a)]
    assert torch.equal(k1[..., 1, 0], torch.zeros_like(k1[..., 1, 0]))
    uv, d = project_points(points, camera_params(k1, pose))
    uv2, d2 = project_points(points, camera_params(k2, pose))
    wh = uv.new_tensor([704, 256])
    good = (d >= 1) & (d < 60) & ((uv >= 0) & (uv <= wh-1)).all(-1)
    assert good.any(-1).all() and torch.equal(d, d2)
    pixel = ((uv2[good]+.5)-2*(uv[good]+.5)).abs().max().item()
    norm = ((uv2[good]+.5)/(2*wh)-(uv[good]+.5)/wh).abs().max().item()
    assert norm < 1e-4 and pixel < 1e-6
    # Same-scale grouping must reproduce the complete original backward projector.
    return x, a, b, dict(indices=indices, valid=int(good.sum()), normalized_max=norm,
                          pixel_max=pixel, labels_equal=sorted(y), seven_rgb_equal=True)


def paired_projection(model, x, a):
    k, pose = x['intrinsics'][:, -1], x['camera_to_ego'][:, -1]
    depth = torch.randn(2, 8, 118, 16, 44).softmax(2)
    context = torch.randn(2, 8, 80, 16, 44)
    back = model.backward_projection
    ref = back(context, depth, camera_params(k, pose))
    groups = [(context[:, s], depth[:, s], camera_params(k[:, s], pose[:, s]))
              for s in (slice(0, 1), slice(1, 8))]
    diff = (ref-backward_bev(back, groups)).abs().max().item()
    assert diff < 1e-6
    # Four high-resolution ray centers have the same centroid as the parent V4 ray.
    old = model.forward_projection.coordinates(k[:, :1].double(), pose[:, :1].double())
    new = model.front_projection.coordinates(a['intrinsics'][:, -1, :1].double(), pose[:, :1].double())
    err = (new.reshape(2, 1, 118, 16, 2, 44, 2, 3).mean((4, 6))-old).abs().max().item()
    assert err < 1e-5
    return dict(backward_equal_scale_max=diff, ray_centroid_max_m=err)


def check_backbones(model, cfg):
    result = []
    for variant in ('small', 'tiny'):
        net = model.img_backbone if variant == cfg['v4a']['variant'] else DINOv3ConvNeXt(cfg['v4a']['weights'], variant)
        with torch.no_grad():
            levels = net.eval()(torch.zeros(1, 3, 256, 704))
        sizes = shapes(levels)
        assert sizes == [[1, c, 256//s, 704//s] for c, s in zip([96, 192, 384, 768], [4, 8, 16, 32])]
        assert not net.audit['missing'] and not net.audit['unexpected']
        result.append(dict(**net.audit, shapes=sizes))
    return result


def check_mode(mode, device, a, y, reference):
    cfg = config(mode)
    torch.manual_seed(0)
    model = build(cfg).to(device)
    model.eval().train()
    backbone = model.img_backbone
    stage4 = backbone.net.stages[3]
    trainable = set(stage4.parameters()) if mode != 'frozen' else set()
    assert {p for p in backbone.parameters() if p.requires_grad} == trainable
    assert not backbone.training and not backbone.net.stem.training
    assert all(not m.training for layer in list(backbone.net.stages)[:3] for m in layer.modules())
    assert stage4.training == bool(trainable)
    opt = optimizer(model, cfg)
    by_group = [g['lr'] for g in opt.param_groups]
    assert by_group == ([1e-4, 5e-6] if trainable else [1e-4])
    assert {p for g in opt.param_groups for p in g['params']} == {p for p in model.parameters() if p.requires_grad}
    if trainable:
        assert set(opt.param_groups[1]['params']) == trainable
    frozen = {n: p.detach().clone() for n, p in backbone.named_parameters() if not p.requires_grad}
    before = {n: p.detach().clone() for n, p in stage4.named_parameters()} if trainable else {}
    fpn, trace = [], []
    def neck(_, inputs, out):
        if torch.is_grad_enabled():
            fpn.append(out)
    def grad_mode(_, inputs, out):
        trace.append((torch.is_grad_enabled(), out.requires_grad))
    hooks = [model.img_neck.register_forward_hook(neck)]
    hooks.extend(m.register_forward_hook(grad_mode) for m in [backbone.net.stem, *backbone.net.stages])
    torch.manual_seed(0)
    pred, raw, losses = training_forward(model, model, a, y, cfg)
    for h in hooks:
        h.remove()
    assert shapes(pred) == reference
    assert shapes(fpn) == [[2, 256, 32, 88], [14, 256, 16, 44]]
    assert trace == ([(False, False)]*4 + [(bool(trainable), bool(trainable))])*2 + [(False, False)]*30
    assert all(int(m.num_batches_tracked) == 4 for m in model.depth_net.modules()
               if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)))
    result = dict(learning_rates=by_group, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  backbone_eval=not backbone.training, grad_mode_checks=len(trace),
                  losses={k: float(v.detach()) for k, v in raw.items()})
    fpn_grad = torch.autograd.grad(losses['scorer'], fpn, retain_graph=True)
    result['scorer_to_fpn'] = [g.norm().item() for g in fpn_grad]
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in fpn_grad)
    losses['depth'].backward(retain_graph=True)
    assert all(p.grad is None for p in backbone.parameters())
    if trainable:
        assert all(p.grad is None for p in model.img_neck.parameters())
    result['depth_to_backbone'] = 0.
    assert model.depth_net.depth_conv[-1].weight.grad.norm() > 0
    opt.zero_grad(set_to_none=True)
    sum(v for k, v in losses.items() if k != 'depth').backward(retain_graph=True)
    if trainable:
        result['planning_to_stage4'] = torch.stack([p.grad.norm() for p in stage4.parameters()]).norm().item()
        assert result['planning_to_stage4'] > 0
    opt.zero_grad(set_to_none=True)
    sum(losses.values()).backward()
    assert all((p.grad is not None) == p.requires_grad for p in model.parameters())
    result['total_grad'] = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg['grad_clip'], error_if_nonfinite=True).item()
    opt.step()
    assert all(p.grad is None for p in backbone.parameters() if not p.requires_grad)
    result['frozen_max_delta'] = max((p.detach()-frozen[n]).abs().max().item()
                                     for n, p in backbone.named_parameters() if n in frozen)
    assert result['frozen_max_delta'] == 0
    if trainable:
        result['stage4_max_delta'] = max((p.detach()-before[n]).abs().max().item()
                                         for n, p in stage4.named_parameters())
        assert result['stage4_max_delta'] > 0
    result.update(passed=True, frozen_grad_none=True)
    print(mode, json.dumps(result), flush=True)
    return result


def main(modes=False):
    cfg = config('trainable')
    proof = dict(sources=sources())
    x, a, y, proof['data'] = paired_data(cfg)
    torch.manual_seed(0)
    model = build(cfg).eval()
    params = list(model.parameters())
    proof.update(parameters=sum(p.numel() for p in params), trainable=sum(p.numel() for p in params if p.requires_grad),
                 weights=check_backbones(model, cfg))
    print(json.dumps({k: v for k, v in proof.items() if k != 'sources'}), flush=True)
    rgb = torch.tensor([255, 64, 0], dtype=torch.uint8).view(1, 1, 3, 1, 1)
    expected = (torch.tensor([1., 64/255, 0.])-torch.tensor([.485, .456, .406]))/torch.tensor([.229, .224, .225])
    torch.testing.assert_close(model.normalize(rgb).flatten(), expected, rtol=0, atol=0)
    proof['projection'] = paired_projection(model, x, a)
    ref_ckpt, = Path('ckpts').glob('cascade_mask_rcnn_r50*40963960.pth')
    assert sha(ref_ckpt) == read(V4/'release.json')['nuimages_sha256']
    torch.manual_seed(0)
    ref = build_v4(read(cfg['v4a']['base']), ref_ckpt).eval()
    current = model.state_dict()
    ref_state = ref.state_dict()
    unchanged = [k for k in ref_state if not k.startswith(('img_backbone.', 'img_neck.', 'image_'))]
    for k in unchanged:
        if k in current:
            assert torch.equal(current[k], ref_state[k]), k
        else:
            # SplitBatchNorm2d replaces depth_net BatchNorm2d with .front/.other copies.
            prefix, leaf = k.rsplit('.', 1)
            for branch in ('front', 'other'):
                split_k = f'{prefix}.{branch}.{leaf}'
                assert split_k in current and torch.equal(current[split_k], ref_state[k]), split_k
    proof['unchanged_state_entries'] = len(unchanged)
    print('CPU checks passed', proof['projection'], flush=True)
    device, proof['device'] = setup()
    assert proof['device']['physical'] == 4
    with torch.no_grad():
        ref_x, _ = move((x, {}), device)
        reference = shapes(ref.to(device)(ref_x, return_details=True))
    del ref, ref_x, current, params
    model.to(device).train()
    opt = optimizer(model, cfg)
    proof['learning_rates'] = [g['lr'] for g in opt.param_groups]
    assert proof['learning_rates'] == [1e-4, 1e-5]
    assert set(opt.param_groups[1]['params']) == set(model.img_backbone.parameters())
    a, y = move((a, y), device)
    outputs = []

    def capture(_, inputs, out):
        if out.requires_grad:
            outputs.append(out)

    hook = model.img_neck.register_forward_hook(capture)
    out, raw, weighted = training_forward(model, model, a, y, cfg)
    hook.remove()
    proof['shapes'] = shapes(out)
    assert proof['shapes'] == reference
    assert shapes(outputs) == [[2, 256, 32, 88], [14, 256, 16, 44]]
    # Exclude the auxiliary depth branch: only the scorer can drive BEV at zero-control initialization.
    grads = torch.autograd.grad(weighted['scorer'], outputs, retain_graph=True)
    proof['scorer_to_neck'] = [g.norm().item() for g in grads]
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
    sum(weighted.values()).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    proof['grad'] = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True).item()
    proof['backbone_grad'] = model.img_backbone.net.stem[0].weight.grad.norm().item()
    assert proof['backbone_grad'] > 0
    proof.update(losses={k: v.item() for k, v in raw.items()}, nodes=verify_device_nodes(), passed=True)
    if modes:
        del model, opt, out, raw, weighted, outputs, grads
        proof['modes'] = {k: check_mode(k, device, a, y, reference)
                          for k in ('frozen', 'stage4_detach_depth')}
        m1, m2 = proof['modes'].values()
        assert m1['losses'] == m2['losses']
        proof.update(forward_equivalent=True, nodes=verify_device_nodes())
        save(AUTO/'units.json', proof)
    else:
        if (WORK/'gate/iterations.jsonl').exists():
            raise FileExistsError('Refusing to replace the original gate units')
        save(WORK/'units.json', proof)
    print(json.dumps({k: v for k, v in proof.items() if k != 'sources'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--modes', action='store_true')
    main(p.parse_args().modes)
