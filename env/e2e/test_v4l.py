"""Stage 0 unit tests for V4-L: shapes, LID inversion, freeze policy, and gradients."""
import sys
from pathlib import Path

# Match the isolated OpenMMLab runtime used by v4b_run_5090.sh.
if Path(sys.prefix).name == ".venv-5090":
    runtime = Path(sys.prefix).parent / "work_dirs/cuda5090/v4"
    sys.path[:0] = [str(runtime / part) for part in ("native", "devkit", "packages")]

import torch

from env.e2e.v4l_runtime import build_model, build_optimizer, load_config
from mmdet3d.models.navsim_planner_v4l import (
    BEV_H, BEV_W, D_BINS, D_MAX, D_MIN, GLOBAL_H, GLOBAL_W,
    depth_to_lid_index, lid_bin_edges,
)


def test_lid_math():
    edges = lid_bin_edges(D_MIN, D_MAX, D_BINS, dtype=torch.float64)
    assert edges.shape == (D_BINS + 1,)
    assert abs(edges[0].item() - D_MIN) < 1e-12
    assert abs(edges[-1].item() - D_MAX) < 1e-12
    assert (torch.diff(edges) > 0).all()

    idx = depth_to_lid_index(edges, D_MIN, D_MAX, D_BINS)
    expected = torch.arange(D_BINS + 1, dtype=torch.float64)
    err = (idx - expected).abs().max().item()
    assert err < 1e-10, f'LID inversion error too large: {err}'
    print(f'[PASS] LID math: max inversion error = {err:.2e}')


def test_freeze_policy(model):
    # Stem and stage1 must be frozen; stage2/3/4 convs trainable; all BNs frozen
    for name, p in model.img_backbone.named_parameters():
        if name.startswith(('conv1', 'bn1', 'layer1')):
            assert not p.requires_grad, f'Expected frozen: {name}'
        elif '.bn' in name or '.downsample.1.' in name:
            assert not p.requires_grad, f'Expected BN frozen: {name}'
        else:
            assert p.requires_grad, f'Expected trainable: {name}'
    print('[PASS] ResNet-50 freeze policy: stem+stage1+all BNs frozen, stage2-4 trainable')


def test_forward_and_backward():
    cfg = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg, load_pretrained=False).to(device)
    test_freeze_policy(model)

    # Training-mode front ASPP pools to 1x1, so BatchNorm needs two samples.
    b = 2
    eye4 = torch.eye(4, device=device).view(1, 1, 4, 4).expand(b, 3, 4, 4).clone()
    c2e = torch.eye(4, device=device).view(1, 1, 1, 4, 4).expand(b, 4, 8, 4, 4).clone()
    k = torch.zeros(b, 4, 8, 3, 3, device=device)
    k[:, :, 0, 0, 0] = 1000.0
    k[:, :, 0, 1, 1] = 1000.0
    k[:, :, 0, 0, 2] = 640.0
    k[:, :, 0, 1, 2] = 368.0
    k[:, :, 1:, 0, 0] = 500.0
    k[:, :, 1:, 1, 1] = 500.0
    k[:, :, 1:, 0, 2] = 320.0
    k[:, :, 1:, 1, 2] = 184.0
    k[:, :, :, 2, 2] = 1.0

    batch = {
        'front': torch.randint(0, 255, (b, 4, 1, 3, 736, 1280), dtype=torch.uint8, device=device),
        'images': torch.randint(0, 255, (b, 4, 7, 3, 368, 640), dtype=torch.uint8, device=device),
        'intrinsics': k,
        'camera_to_ego': c2e,
        'ego_to_current': eye4,
        'ego_status': torch.tensor([[8.0, 0.0, 0.0, 0.0]], device=device).repeat(b, 1),
        'command': torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=device).repeat(b, 1),
    }

    model.train()
    bev, (f_depth, o_depth) = model.encode_bev(batch, return_depth=True)
    assert bev.shape == (b, 256, BEV_H, BEV_W), f'Bad BEV shape: {bev.shape}'
    assert f_depth.shape == (b, 1, D_BINS, 46, 80), f'Bad front depth shape: {f_depth.shape}'
    assert o_depth.shape == (b, 7, D_BINS, 23, 40), f'Bad other depth shape: {o_depth.shape}'
    assert torch.isfinite(bev).all()

    out = model.planner_head(bev, batch['ego_status'], batch['command'])
    assert out['poses'].shape == (b, 8, 3)
    assert out['score'].shape == (b, 64)
    assert model.planner_head.scorer.coords.shape == (GLOBAL_H * GLOBAL_W, 2)

    # Check backward reaches stage2-4 and depth_net
    loss = out['z_safe'].sum() + f_depth.sum() + o_depth.sum()
    loss.backward()
    stage4_grad = model.img_backbone.layer4[0].conv1.weight.grad
    assert stage4_grad is not None and stage4_grad.abs().sum().item() > 0.0
    assert model.img_backbone.layer1[0].conv1.weight.grad is None

    opt = build_optimizer(model, cfg)
    assert len(opt.param_groups) == 2
    print(
        f'[PASS] Forward/Backward on {device}: '
        f'BEV={tuple(bev.shape)}, front_depth={tuple(f_depth.shape)}, '
        f'other_depth={tuple(o_depth.shape)}, global_tokens={GLOBAL_H * GLOBAL_W}'
    )


if __name__ == '__main__':
    test_lid_math()
    test_forward_and_backward()
