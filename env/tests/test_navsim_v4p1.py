"""Gate 0 on guarded PPU, including real V4 inputs and the frozen Ep8 EMA."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from env.e2e import v4_runtime as v4
from env.e2e.v3_data import read, save
from env.e2e.v4_data import V4Dataset
from env.e2e.v4p1_eval import export_batch, rescore, slices
from env.e2e.v4p1_runtime import CONFIG, build, config, identity, training_forward
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import geometric_targets
from mmdet3d.models.fbbev.planner_head.navsim_v4p1 import select
from mmdet3d.models.fbbev.planner_head.v4p1_losses import (
    margin_loss, progress_loss, progress_targets, safety_bce,
)


def synthetic(device):
    gt = torch.zeros(4, 8, 3, device=device)
    t = torch.arange(1., 9., device=device)
    gt[1, :, 0] = t / 4
    gt[2:, :, 0] = 2 * t
    gt[3, 4:, 0] = 8
    gt[3, 4:, 1] = t[:4] * 2
    gt[3, 4:, 2] = torch.pi / 2
    poses = gt[:, None].expand(-1, 64, -1, -1).clone()
    poses[:, 1, :, 1] = torch.where(t % 2 == 1, 1.5, -1.5)
    poses[:, 1, -1, 1] = 0
    poses[:, 2, :, 0] = 0
    poses[:, 2, :, 1] = 2 * t
    poses[:, 3, :, 0] *= 2
    poses[:, 4, :, 0] *= .9
    poses[:, 5, 2, 1] = 5.
    poses[:, 6, 1, 2] = torch.pi
    poses[:, 7, -1, 0] = 4
    poses[3, 8, :, 0] = 2 * t
    poses[3, 8, :, 1:] = 0
    poses.requires_grad_()
    targets = progress_targets(poses, gt)
    d, y = targets['D_pred'], targets['target_prog']
    assert not y.requires_grad and torch.isfinite(y).all() and (y[:2] == 1).all()
    assert (targets['D_GT'] == gt.new_tensor([0, 2, 16, 16])).all()
    assert d[2, 0] == 16 and d[2, 1:3].max() < 4 and d[3, 0] == 16 and d[3, 8] <= 8
    assert y[2, 3] == 1 and torch.isclose(y[2, 4], gt.new_tensor(.9))
    assert torch.isclose(progress_targets(poses, gt, .9)['target_prog'][2, 4], gt.new_tensor(1.))
    assert d[2, 5] == 4 and d[2, 6] == 2 and d[2, 7] == 4
    # All candidates fail road and collision geometry. Verify the exact BCE
    # gradient, including stopped frames and every single unsafe logit.
    boxes = gt.new_zeros(4, 1, 8, 5)
    boxes[..., 2:4] = 100.
    labels = dict(has_valid_map=torch.ones(4, device=device), sdf=gt.new_full((4, 480, 880), -1.),
                  future_boxes=boxes, future_valid=torch.ones(4, 1, 8, device=device))
    layer = dict(traj_8=poses, traj_20=poses)
    unsafe = geometric_targets(layer, labels, gt.new_zeros(4, 4))
    assert not unsafe[..., :2].any()
    z = gt.new_full((4, 64), -.37, requires_grad=True)
    progress_loss(dict(layers=[layer], z_prog=z), gt, 1.).backward()
    torch.testing.assert_close(z.grad, (z.detach().sigmoid() - y) / y.numel())
    assert poses.grad is None and (z.grad.abs() > 0).all()
    # Positive-only smoothing, hinge sign, inactive pairs, homogeneous frames.
    logits = gt.new_zeros(1, 2, 1, requires_grad=True)
    safety_bce(logits, gt.new_tensor([[[1.], [0.]]]), .02).backward()
    torch.testing.assert_close(logits.grad.flatten(), gt.new_tensor([-.24, .25]))
    binary = gt.new_tensor([[1., 0.], [1., 1.]])
    assert margin_loss(gt.new_tensor([[2., 1.], [0., 9.]]), binary, 3.) == 2.
    assert margin_loss(gt.new_tensor([[4., 0.], [0., 9.]]), binary, 3.) == 0.
    return dict(distances=d[2, :8].tolist(), unsafe_nonzero=int(z.grad.count_nonzero()), stopped=int(y[:2].numel()))


def real(cfg, device, root):
    dataset = V4Dataset(cfg, 'train')
    # Include a real stop and a moving frame in the exported slice audit.
    stopped = next(i for i in range(1, len(dataset))
                   if np.linalg.norm(np.diff(dataset.record(i)[2][:, :2], axis=0, prepend=0), axis=1).sum() <= 2.)
    x, y = v4.move(next(iter(DataLoader(dataset, batch_size=2, sampler=[0, stopped]))), device)
    off = dict(cfg, freeze_non_scorer=False, use_progress_head=False, use_margin_ranking=False,
               unilateral_label_smooth_eps=0.)
    torch.manual_seed(0)
    base = v4.build(read(cfg['base']), cfg['nuimages']).to(device)
    torch.manual_seed(0)
    disabled = build(off).to(device)
    assert base.state_dict().keys() == disabled.state_dict().keys()
    with torch.no_grad():
        for model in (base, disabled):
            model.eval()
        ref = base(x, return_details=True)
        torch.testing.assert_close(disabled(x, return_details=True), ref, rtol=0, atol=0)
        base.train()
        disabled.train()
        torch.manual_seed(7)
        expected = v4.training_forward(base, base, x, y, read(cfg['base']))
        torch.manual_seed(7)
        actual = training_forward(disabled, disabled, x, y, off)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del base, disabled, expected, actual
    torch.manual_seed(0)
    enabled = dict(cfg, use_progress_head=True, freeze_non_scorer=False, progress_detach_shared_feat=False)
    model = build(enabled).to(device).eval()
    scorer = model.planner_head.scorer
    with torch.no_grad():
        enabled_eval = model(x, return_details=True)
        for k in ('z_safe', 'z_im', 'layers'):
            torch.testing.assert_close(enabled_eval[k], ref[k], rtol=0, atol=0)
    with v4.DeterministicSampling():
        pred = model(x, return_details=True)
    z = pred['z_prog']
    assert z.shape == (2, 64) and torch.isfinite(z).all()
    z.retain_grad()
    progress_loss(pred, y['target'], cfg['rho']).backward()
    norm = torch.stack([p.grad.norm() for p in scorer.progress_head.parameters()]).norm()
    assert torch.isfinite(norm) and norm > 0 and torch.isfinite(z.grad).all()
    assert all(p.grad is None for p in model.planner_head.v4.layers.parameters())
    assert model.position[-1].weight.grad.norm() > 0
    assert scorer.shared.command_gate.weight.grad.norm() > 0
    assert all(p.grad is None for p in scorer.im.parameters())
    model.zero_grad(set_to_none=True)
    scorer.progress_detach_shared_feat = True
    bev = pred['bev'].detach().requires_grad_()
    traj = pred['layers'][-1]['traj_8'].detach().requires_grad_()
    command = torch.eye(4, device=device)[:2]
    a = scorer(bev, traj, x['ego_status'], command)[2]
    b = scorer(bev, traj, x['ego_status'], command.flip(0))[2]
    change = (a - b).abs().max().item()
    assert change > 1.e-6
    a.mean().backward()
    assert bev.grad is None and traj.grad is None and all(p.grad is None for p in scorer.shared.parameters())
    assert all(p.grad is not None for p in scorer.progress_head.parameters())
    data = export_batch(pred, x, y, cfg['rho'])
    np.savez(root / 'probe.npz', **data)
    with np.load(root / 'probe.npz') as f:
        assert all(f[k].shape == (2, 64) for k in ('z_road', 'z_col', 'z_hw', 'z_im', 'z_prog'))
        params = model.planner_head.energy_cfg
        np.testing.assert_array_equal(rescore(f, params), f['selected'])
        sliced = slices(f, f['selected'])
        assert sliced['all']['all64']['n'] == 128
        assert sliced['D_GT<=2m']['frames'] == sliced['D_GT>2m']['frames'] == 1
        assert (f['target_prog'][1] == 1.).all()
    params = dict(params, T_road=2., T_col=3., T_hw=1.5, im_clip=.25, im_topk=16, w_prog=.4)
    logits = [pred[k] for k in ('z_safe', 'z_im', 'z_prog', 'jerk_norm')]
    test = select(*logits, **params)
    np.testing.assert_array_equal(rescore(data, params), test['selected'].cpu().numpy())
    assert test['imitation'].abs().max() <= .25
    torch.testing.assert_close(test['score'] - test['fixed'] - test['imitation'], -.4 * (1. - z.sigmoid()))
    del model, pred, ref
    # A real Ep8 EMA update, including frozen BN buffers and generator noise.
    frozen = dict(enabled, freeze_non_scorer=True)
    ft = build(frozen).to(device)
    trainable = [p for p in ft.parameters() if p.requires_grad]
    assert set(trainable) == set(ft.planner_head.scorer.parameters())
    assert not ft.training and not ft.planner_head.v4.training and ft.planner_head.scorer.training
    before = {k: v.clone() for k, v in ft.named_buffers()}
    param = ft.planner_head.scorer.progress_head[-1].weight
    initial = param.detach().clone()
    opt = torch.optim.AdamW(trainable, lr=1.e-4)
    _, raw, weighted = training_forward(ft, ft, x, y, frozen)
    assert set(weighted) == {'scorer', 'loss_prog'}
    sum(weighted.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    opt.step()
    assert not torch.equal(param, initial) and all(torch.equal(v, before[k]) for k, v in ft.named_buffers())
    return dict(off_eval_and_train_max_abs=0., shape=list(z.shape), grad_norm=norm.item(),
                command_delta=change, frozen_loss=raw['loss_prog'].item(), export=sliced)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=CONFIG)
    args = parser.parse_args()
    cfg = config(args.config)
    root = Path(cfg['work_dir']) / 'gate0'
    root.mkdir(parents=True, exist_ok=True)
    device, proof = v4.setup()
    binding = identity(cfg, args.config)
    results = synthetic(device)
    print(results, flush=True)
    results.update(real(cfg, device, root))
    verify_device_nodes()
    assert binding == identity(cfg, args.config)
    summary = dict(passed=True, identity=binding, device=proof, **results)
    save(root / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
