"""Minimal real-data + physical PPU 4 verification for DirectE2E nuScenes (zero det/seg heads)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mmdet3d.models.fbbev.planner_head.mmp_geometry import lane_direction_compliance, rasterize_lane_dir, safety_geometry, sample_bev
from mmdet3d.models.fbbev.planner_head.nuscenes_e2e_losses import planning_losses
from mmdet3d.models.fbbev.view_transformation.navsim_projection import NativeLSS, align_history
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner
from env.e2e.build_nuscenes_cache import build_cache
from env.e2e.nuscenes_data import NuScenesE2EDataset


def verify_geometry(device):
    point = torch.tensor([30.0, 5.0, 0.0], device=device)
    lss = NativeLSS().to(device)
    r = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device)
    ext = torch.eye(4, device=device).expand(1, 6, 4, 4).clone()
    ext[:, :, :3, :3] = r
    k = torch.tensor([[100.0, 0.0, 7.5 - 100.0 * 5.0 / 30.0], [0.0, 100.0, 7.5], [0.0, 0.0, 1.0]], device=device)
    k = k.expand(1, 6, 3, 3).clone()
    xyz = lss.coordinates(k, ext)
    assert torch.allclose(xyz[0, :, 58, 0, 0], point.expand(6, 3), atol=1e-5)

    ctx = torch.zeros(1, 6, 80, 16, 44, device=device)
    ctx[:, :, :, 0, 0] = 1.0
    depth = torch.zeros(1, 6, 118, 16, 44, device=device)
    depth[:, :, 58, 0, 0] = 1.0
    bev = lss(ctx, depth, k, ext)
    assert bev[0, 0].argmax().item() == 74 * 128 + 92
    assert abs(sample_bev(bev, torch.tensor([[[30.25, 5.25]]], device=device))[0, 0, 0].item() - 6.0) < 1e-4

    warped, mask = align_history(bev, torch.eye(4, device=device)[None])
    assert torch.equal(warped, bev) and mask.all()

    boxes = torch.zeros(1, 32, 6, 5, device=device)
    bvalid = torch.zeros(1, 32, 6, dtype=torch.bool, device=device)
    sdf = torch.full((1, 288, 288), -10.0, device=device)
    has_map = torch.ones(1, dtype=torch.bool, device=device)
    valid = torch.ones(1, 6, dtype=torch.bool, device=device)
    path = torch.tensor([0.0, 40.0], device=device).expand(1, 1, 6, 2).clone().requires_grad_()
    geo = safety_geometry(path, valid, boxes, bvalid, sdf, has_map, exempt_stopped=False)
    grad = torch.autograd.grad(geo['road'].sum(), path)[0]
    assert geo['road'].item() == 0.0 and torch.count_nonzero(grad) == 0

    boxes[0, 0] = torch.tensor([3.5, 0.0, 2.0, 2.0, 0.0], device=device)
    bvalid[0, 0] = True
    stopped = torch.zeros(1, 1, 6, 2, device=device, requires_grad=True)
    geo_c = safety_geometry(stopped, valid, boxes, bvalid, sdf, has_map, exempt_stopped=False)
    assert geo_c['coll'].item() > 0.0 and not geo_c['nc'].item()

    # Verify intersection conflict masking and finite path gradient on wrong-way motion.
    cross = rasterize_lane_dir([np.array([[0.0, 0.0], [20.0, 0.0]]), np.array([[10.0, -10.0], [10.0, 10.0]])])
    ix_c, iy_c = int(round((10.0 + 16.0) / 0.5 - 0.5)), int(round((0.0 + 32.0) / 0.5 - 0.5))
    assert cross[0, iy_c, ix_c] == 0 and cross[1, iy_c, ix_c] == 0, 'Crossing lanes must be masked to (0,0)'
    lane_t = torch.from_numpy(rasterize_lane_dir([np.array([[0.0, 0.0], [20.0, 0.0]])]))[None].to(device)
    wrong = torch.stack([torch.tensor([10.0 - 1.0 * s, 0.0], device=device) for s in range(1, 7)])[None, None].requires_grad_()
    ddc_out = lane_direction_compliance(wrong, valid, lane_t, has_map)
    ddc_grad = torch.autograd.grad(ddc_out['ddc_loss'].sum(), wrong)[0]
    assert (not ddc_out['ddc'].item()) and ddc_out['ddc_loss'].item() > 0.0 and torch.isfinite(ddc_grad).all() and ddc_grad.abs().max().item() > 0.0
    return dict(
        lss_peak_yx=[74, 92],
        outside_road_grad_zero=True,
        stopped_coll_loss=float(geo_c['coll'].item()),
        ddc_conflict_masked=True,
        ddc_wrong_way_loss=float(ddc_out['ddc_loss'].item()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/e2e/nuscenes_base.json'))
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--nuimages', type=Path, default=Path('ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    from env.navsim.device_guard import initialize_guard
    device_proof = initialize_guard()
    device = torch.device('cuda:0')
    cfg = json.loads(args.config.read_text())
    torch.manual_seed(0)

    geo_cpu = verify_geometry(torch.device('cpu'))
    geo_ppu = verify_geometry(device)

    smoke_cache = args.out / 'smoke_cache'
    if not (smoke_cache / 'train' / 'lane_dir.npy').exists():
        build_cache(args.data_root, smoke_cache, workers=1, limit=16)

    ds = NuScenesE2EDataset(args.data_root, smoke_cache, split='train', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    anchors = torch.from_numpy(np.load(smoke_cache / 'anchors_64_disp.npy'))
    model = NuScenesE2EPlanner(args.config, anchors).to(device)
    assert not hasattr(model, 'aux_heads'), 'DirectE2E must have zero detection/segmentation heads'
    assert model.planner_head.num_quality == int(cfg.get('num_quality', 6))
    init_info = model.load_nuimages(args.nuimages)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    step_losses = []
    for s in range(2):
        items = [ds[s * 2], ds[s * 2 + 1]]
        x = {k: torch.stack([it[0][k] for it in items]).to(device) for k in items[0][0]}
        y = {k: torch.stack([it[1][k] for it in items]).to(device) for k in items[0][1]}
        out = model(x, return_details=True)
        parts = planning_losses(out, y, x['ego_status'])
        assert all(torch.isfinite(v).all() for v in parts.values()), f'Nonfinite loss: {parts}'
        opt.zero_grad(set_to_none=True)
        parts['total'].backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        nonfinite = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
        assert not missing and not nonfinite, f'missing={missing[:5]}, nonfinite={nonfinite[:5]}'
        opt.step()
        step_losses.append({k: float(v.item()) for k, v in parts.items()})

    state = model.state_dict()
    poses_by_mode = {}
    for mode in ('expected_pdms', 'calibrated_pdms', 'legacy'):
        inf = NuScenesE2EPlanner(args.config, anchors, scoring_mode=mode).to(device).eval()
        inf.load_state_dict(state, strict=True)
        with torch.inference_mode():
            p1 = inf(x)
            p2 = inf(x)
        repeat_diff = float((p1 - p2).abs().max().item())
        assert repeat_diff < 1e-4 and torch.isfinite(p1).all() and tuple(p1.shape) == (2, 6, 3), f'repeat_diff={repeat_diff}'
        poses_by_mode[mode] = dict(shape=list(p1.shape), repeat_max_diff=repeat_diff, mean_end_x=float(p1[:, -1, 0].mean().item()))

    report = dict(
        status='ok',
        aux_heads_present=False,
        device_proof=device_proof,
        geo_cpu=geo_cpu,
        geo_ppu=geo_ppu,
        initialization=init_info,
        two_step_losses=step_losses,
        inference_modes=poses_by_mode,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / (1024**2),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'smoke_verified.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
