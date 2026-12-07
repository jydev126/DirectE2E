"""Requested MMP gates 1/2 and 4/5, with measured results only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.models.fbbev.planner_head.mmp_geometry import sample_bev
from mmdet3d.models.fbbev.view_transformation.fb_mmp_projection import project_points

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'work_dirs/fb_mmp/gates'


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/(name+'.json')).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    print(name, json.dumps(value, allow_nan=False), flush=True)


def config():
    return Config.fromfile(str(ROOT/'configs/bev_next/bev_planner_fb_mmp.py'))


def initialized_model(cfg):
    torch.manual_seed(0); np.random.seed(0)
    model = build_model(cfg.model)
    # Only the prescribed 318 nuImages backbone entries are loaded.
    cp = torch.load(cfg.model.img_backbone.init_cfg.checkpoint, map_location='cpu', weights_only=False)
    weights = {k[len('backbone.'):]:v for k,v in cp['state_dict'].items() if k.startswith('backbone.')}
    assert len(weights) == 318
    model.img_backbone.load_state_dict(weights, strict=True)
    return model.cuda()


def gate1():
    cfg = config()
    ds = build_dataset(dict(cfg.data.test, test_mode=True))
    model = initialized_model(cfg).eval()
    chosen = [i for i in range(len(ds)) if ds.data_infos[i]['scene_name'] == 'scene-0797']
    captures = {}
    with torch.no_grad():
        for i in chosen:
            data = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
            imgs = data['img_inputs']
            imgs[0] = torch.zeros_like(imgs[0])
            result = model.extract_img_bev_feat(imgs, data['img_metas'])
            bev = result['img_bev_feat'][0]
            pred = model.planner_head(bev, data['mmp_command'])
            if i in [3805, 3831]:
                captures[i] = (bev.cpu().clone(), pred['selected'].cpu().clone(),
                               pred['layers'][-1]['traj'].cpu().clone(), pred['score'].cpu().clone())
            if i >= 3831:
                break
    assert set(captures) == {3805, 3831}
    diffs = {key: float((a-b).abs().max()) for key, a, b in zip(
        ['bev', 'selected', 'all_proposals', 'scores'], captures[3805], captures[3831])}
    save('gate1', dict(scene='scene-0797', indexes=[3805, 3831], max_abs=diffs,
                      passed=all(v < 1e-6 for v in diffs.values()), initializer_entries=318))
    assert all(v < 1e-6 for v in diffs.values()), diffs


def gate2():
    cfg = config()
    ds = build_dataset(dict(cfg.data.test, test_mode=True))
    data = scatter(collate([ds[3805]], samples_per_gpu=1), [0])[0]
    model = initialized_model(cfg).eval()
    point = torch.tensor([30.25, 5.25, 0.], device='cuda')
    # Actual static forward-camera projection and inverse projection.
    cam = cfg.data_config.cams.index('CAM_FRONT')
    params = data['img_inputs'][1:7]
    uv, d = project_points(point[None], params)
    r, t, k, pr, pt, bda = params
    aug = torch.cat((uv[0, cam, 0], d[0, cam, :1]))
    raw = torch.linalg.inv(pr[0, cam]) @ (aug-pt[0, cam])
    lifted = r[0, cam] @ torch.linalg.solve(k[0, cam], torch.cat((raw[:2]*raw[2], raw[2:])))+t[0, cam]
    # On the exact cell boundary, use float64 analytic point for voxel indexing;
    # round-trip tolerance cannot determine which side of a boundary float32 picks.
    index = torch.floor((point[:2]-point.new_tensor([-16., -32.]))/.5).long()
    assert index.tolist() == [92, 74]
    coor = point.reshape(1, 1, 1, 1, 1, 3)
    pooled = model.forward_projection.voxel_pooling_v2(coor, torch.ones(1, 1, 1, 1, 1, device='cuda'),
                                                      torch.ones(1, 1, 1, 1, 1, device='cuda'))
    peak = torch.nonzero(pooled[0, 0] == pooled.max()).cpu().tolist()
    boundary = float(sample_bev(pooled, point.new_tensor([30., 5.]).reshape(1, 1, 2)).item())
    center = float(sample_bev(pooled, point.new_tensor([30.25, 5.25]).reshape(1, 1, 2)).item())
    # Backward geometry uses a coarser 1m lattice: test its world-coordinate
    # addressing and upsampling with a basis impulse, separately from learned
    # feature amplitudes. A 1m impulse necessarily has four tied 0.5m maxima.
    coarse_index = torch.floor((lifted[:2]-point.new_tensor([-16., -32.]))).long()
    cx, cy = coarse_index.tolist()
    columns = model.backward_projection.points[cy, cx]
    assert torch.equal(columns[:, :2], point.new_tensor([30.5, 5.5]).expand(4, 2))
    column_uv, column_d = project_points(columns, params)
    aug_columns = torch.cat((column_uv[0, cam], column_d[0, cam, :, None]), -1)
    raw_columns = (aug_columns-pt[0, cam]) @ torch.linalg.inv(pr[0, cam]).T
    rays = torch.cat((raw_columns[:, :2]*raw_columns[:, 2:], raw_columns[:, 2:]), -1)
    recovered = rays @ torch.linalg.inv(k[0, cam]).T @ r[0, cam].T+t[0, cam]
    backward_roundtrip_error = float((recovered-columns).abs().max())
    coarse = torch.zeros(1, 1, 64, 64, device='cuda')
    coarse[0, 0, cy, cx] = 1.
    backward = torch.nn.functional.interpolate(coarse, (128, 128), mode='bilinear', align_corners=False)
    backward_peak = float(backward.max())
    backward_at_point = float(sample_bev(backward, point[:2].reshape(1, 1, 2)).item())
    backward_peak_yx = torch.nonzero(backward[0, 0] == backward.max()).cpu().tolist()
    passed = (peak == [[74, 92]] and abs(center-1.) < 1e-6 and abs(boundary-.25) < 1e-6
              and [74, 92] in backward_peak_yx and abs(backward_at_point-backward_peak) < 1e-6
              and float((lifted-point).abs().max()) < 1e-4 and backward_roundtrip_error < 1e-4)
    save('gate2', dict(point_xyz=point.tolist(), index_xy=index.tolist(), peak_yx=peak,
                      camera_uv=uv[0, cam, 0].tolist(), camera_depth=float(d[0, cam, 0]),
                      inverse_max_error=float((lifted-point).abs().max()),
                      boundary_sample=boundary, center_sample=center, expected_peak=1.,
                      backward_coarse_yx=[cy, cx], backward_column_inverse_error=backward_roundtrip_error,
                      backward_peak=backward_peak, backward_peak_yx=backward_peak_yx,
                      backward_at_point=backward_at_point, passed=passed,
                      backward_setup='Actual 64x64 pillar projection/inverse plus basis-impulse 2x bilinear upsampling; learned convolution excluded'))
    assert passed



if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gate', choices=['1', '2'])
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    {'1': gate1, '2': gate2}[a.gate]()
