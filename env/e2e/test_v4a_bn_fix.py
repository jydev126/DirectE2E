"""Unit tests for V4-A mixed-resolution BN fix (joint 8-cam BN1d + SplitBatchNorm2d)."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from env.e2e.v4_runtime import move, setup, training_forward
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_runtime import build, config, optimizer
from mmdet3d.models.navsim_planner_v4a import SplitBatchNorm2d


def _collect_se_and_bn(model, batches, device):
    """Run eval forward passes and collect BN1d standardized outputs, SE saturation, and SplitBN2d stats."""
    model.eval()
    bn = model.depth_net.bn
    rm = bn.running_mean.detach().cpu().double()
    rv = bn.running_var.detach().cpu().double()
    rstd = torch.sqrt(rv + bn.eps)

    bn1d_z_front, bn1d_z_other = [], []
    se_gates = {'depth_se': [], 'context_se': []}
    bn2d_z = {'front': {}, 'other': {}}

    hooks = []

    def bn1d_hook(mod, inp, out):
        # inp[0]: (B*8, 27) where camera 0 is front and cameras 1..7 are surround
        x = inp[0].detach().cpu().double().view(-1, 8, 27)
        z = (x - rm) / rstd
        bn1d_z_front.append(z[:, :1].reshape(-1, 27))
        bn1d_z_other.append(z[:, 1:].reshape(-1, 27))

    hooks.append(bn.register_forward_hook(bn1d_hook))
    hooks.append(model.depth_net.depth_se.gate.register_forward_hook(
        lambda m, i, o: se_gates['depth_se'].append(o.detach().cpu().flatten(1))))
    hooks.append(model.depth_net.context_se.gate.register_forward_hook(
        lambda m, i, o: se_gates['context_se'].append(o.detach().cpu().flatten(1))))

    for name, mod in model.depth_net.named_modules():
        if isinstance(mod, SplitBatchNorm2d):
            for branch in ('front', 'other'):
                sub = getattr(mod, branch)
                bn2d_z[branch][name] = []

                def make_h(b_name, l_name, sub_bn):
                    def h(m, inp, out):
                        # Standardized pre-affine z = (x - rm) / sqrt(rv + eps)
                        x = inp[0].detach()
                        rm2 = sub_bn.running_mean.view(1, -1, 1, 1)
                        rs2 = torch.sqrt(sub_bn.running_var.view(1, -1, 1, 1) + sub_bn.eps)
                        z = (x - rm2) / rs2
                        bn2d_z[b_name][l_name].append((z.mean(dim=(0, 2, 3)).cpu(), z.var(dim=(0, 2, 3), unbiased=False).cpu()))
                    return h

                hooks.append(sub.register_forward_hook(make_h(branch, name, sub)))

    with torch.no_grad():
        for x, _y in batches:
            x_gpu = {k: v.to(device, non_blocking=True) for k, v in x.items()}
            out = model(x_gpu, return_details=True)
            assert torch.isfinite(out['poses']).all() and torch.isfinite(out['score']).all()

    for h in hooks:
        h.remove()

    zf = torch.cat(bn1d_z_front, dim=0)
    z7 = torch.cat(bn1d_z_other, dim=0)
    se_sat = {}
    for k, vals in se_gates.items():
        g = torch.cat(vals, dim=0)
        se_sat[k] = float(((g < 0.01) | (g > 0.99)).float().mean().item() * 100.0)

    bn2d_summary = {}
    for branch in ('front', 'other'):
        mean_abs_mu, mean_var = [], []
        for lname, pairs in bn2d_z[branch].items():
            mu = torch.stack([p[0] for p in pairs]).mean(0).abs().mean().item()
            va = torch.stack([p[1] for p in pairs]).mean(0).mean().item()
            mean_abs_mu.append(mu)
            mean_var.append(va)
        bn2d_summary[branch] = dict(
            avg_abs_z_mean=float(sum(mean_abs_mu) / len(mean_abs_mu)),
            avg_z_var=float(sum(mean_var) / len(mean_var)),
        )

    return dict(
        bn1d_front_max_abs_z=float(zf.abs().max().item()),
        bn1d_other_max_abs_z=float(z7.abs().max().item()),
        bn1d_fx_front_z_mean=float(zf[:, 0].mean().item()),
        bn1d_fx_other_z_mean=float(z7[:, 0].mean().item()),
        se_sat_pct=se_sat,
        bn2d=bn2d_summary,
    )


def main():
    device, proof = setup()
    cfg = config('frozen')
    ds = V4ADataset(cfg, 'train')
    loader = DataLoader(Subset(ds, list(range(80))), batch_size=8, shuffle=False, num_workers=2)
    batches = list(loader)
    assert len(batches) == 10

    torch.manual_seed(0)
    model = build(cfg).to(device)
    opt = optimizer(model, cfg)

    # Verify architecture: 1 BatchNorm1d(27) + 13 SplitBatchNorm2d (26 leaf BatchNorm2d) in depth_net
    split_bns = [m for m in model.depth_net.modules() if isinstance(m, SplitBatchNorm2d)]
    leaf_bn2ds = [m for m in model.depth_net.modules() if isinstance(m, nn.BatchNorm2d)]
    bn1ds = [m for m in model.depth_net.modules() if isinstance(m, nn.BatchNorm1d)]
    assert len(bn1ds) == 1 and len(split_bns) == 13 and len(leaf_bn2ds) == 26

    # (b1) Check SE saturation at random init (after 1 warmup batch in train mode to populate BN running stats)
    model.train()
    x0, y0 = move(batches[0], device)
    with torch.no_grad():
        _ = model.encode_bev(x0, return_depth=False)
    init_stats = _collect_se_and_bn(model, batches[:2], device)
    assert init_stats['se_sat_pct']['depth_se'] < 5.0, init_stats
    assert init_stats['se_sat_pct']['context_se'] < 5.0, init_stats

    # (a, b2, c, d) Run 10 real training steps from fresh model and verify:
    # - num_batches_tracked == 4 * steps for BN1d and every SplitBatchNorm2d.{front,other}
    # - zero NaN/Inf, valid gradient routing, frozen backbone unchanged
    # - eval BN1d standardized values bounded (no 273-sigma explosion) & preserve 2x focal separation
    # - eval Depth SE & Context SE saturation < 5%
    # - SplitBatchNorm2d front/other stats diverge naturally without cross-overwriting
    torch.manual_seed(0)
    model = build(cfg).to(device)
    opt = optimizer(model, cfg)
    frozen_snap = {n: p.detach().clone() for n, p in model.img_backbone.named_parameters()}

    model.train()
    losses_hist = []
    for step, batch in enumerate(batches, 1):
        x, y = move(batch, device)
        pred, raw, weighted = training_forward(model, model, x, y, cfg)
        total = sum(weighted.values())
        assert torch.isfinite(total), f'Non-finite loss at step {step}'
        total.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad: {name}'
            else:
                assert p.grad is None, f'Unexpected grad on frozen param: {name}'
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg['grad_clip'], error_if_nonfinite=True
        ).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses_hist.append(dict(step=step, total=float(total.detach()), depth=float(raw['depth'].detach()), grad=grad_norm))

        # Check num_batches_tracked == 4 * step for BN1d and ALL 26 leaf BN2ds
        assert int(model.depth_net.bn.num_batches_tracked) == 4 * step
        for m in model.depth_net.modules():
            if isinstance(m, SplitBatchNorm2d):
                assert int(m.front.num_batches_tracked) == 4 * step
                assert int(m.other.num_batches_tracked) == 4 * step

    # Frozen backbone untouched
    for n, p in model.img_backbone.named_parameters():
        assert torch.equal(p.detach(), frozen_snap[n]), f'Frozen param modified: {n}'

    post_stats = _collect_se_and_bn(model, batches[:4], device)
    assert post_stats['bn1d_front_max_abs_z'] < 5.0, post_stats
    assert post_stats['bn1d_other_max_abs_z'] < 5.0, post_stats
    # Preserve real 2x focal length separation: front fx z > +1.5, other fx z < -0.2
    assert post_stats['bn1d_fx_front_z_mean'] > 1.5 and post_stats['bn1d_fx_other_z_mean'] < -0.2, post_stats
    assert post_stats['se_sat_pct']['depth_se'] < 5.0, post_stats
    assert post_stats['se_sat_pct']['context_se'] < 5.0, post_stats
    # SplitBatchNorm2d train/eval distribution consistency
    assert post_stats['bn2d']['front']['avg_abs_z_mean'] < 0.5, post_stats
    assert post_stats['bn2d']['other']['avg_abs_z_mean'] < 0.5, post_stats
    # Verify front and other SplitBatchNorm2d actually hold distinct running stats
    aspp4_bn = model.depth_net.depth_conv[3].aspp4.bn
    gap_bn = model.depth_net.depth_conv[3].global_avg_pool[2]
    assert not torch.allclose(aspp4_bn.front.running_var, aspp4_bn.other.running_var)
    assert not torch.allclose(gap_bn.front.running_mean, gap_bn.other.running_mean)

    # Also verify stage4_detach_depth mode: zero depth grad to neck/backbone, nonzero planning grad to stage4,
    # and num_batches_tracked == 4 after 1 step (no double update on reduce_conv replay!)
    cfg_s4 = config('stage4_detach_depth')
    torch.manual_seed(0)
    m_s4 = build(cfg_s4).to(device).train()
    x1, y1 = move(batches[0], device)
    _, _, w_s4 = training_forward(m_s4, m_s4, x1, y1, cfg_s4)
    assert int(m_s4.depth_net.bn.num_batches_tracked) == 4
    for m in m_s4.depth_net.modules():
        if isinstance(m, SplitBatchNorm2d):
            assert int(m.front.num_batches_tracked) == 4 and int(m.other.num_batches_tracked) == 4
    w_s4['depth'].backward(retain_graph=True)
    assert all(p.grad is None for p in m_s4.img_backbone.parameters())
    assert all(p.grad is None for p in m_s4.img_neck.parameters())
    m_s4.zero_grad(set_to_none=True)
    sum(v for k, v in w_s4.items() if k != 'depth').backward()
    stage4_grad = torch.stack([p.grad.norm() for p in m_s4.img_backbone.net.stages[3].parameters()]).norm().item()
    assert stage4_grad > 0 and torch.isfinite(torch.tensor(stage4_grad))

    report = dict(
        passed=True,
        init_stats=init_stats,
        post_10steps_stats=post_stats,
        losses_step1_to_10=[losses_hist[0], losses_hist[-1]],
        stage4_planning_grad=stage4_grad,
        aspp4_var_ratio_med=float((aspp4_bn.front.running_var / (aspp4_bn.other.running_var + 1e-5)).median().item()),
        gap_var_ratio_med=float((gap_bn.front.running_var / (gap_bn.other.running_var + 1e-5)).median().item()),
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
