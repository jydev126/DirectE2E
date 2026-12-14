"""Compute a scene of BEV Input x Gradient for an existing validation replay job."""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
import torch
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from env.runtime import digest, load_config
from env.evaluation.bev_attribution import planning_dataset, waypoint_attributions
from env.evaluation.replay_contract import E2E_ARCHITECTURES, is_e2e_config, replay_inputs, validate_e2e_checkpoint
from env.navsim.device_guard import initialize_guard

E2E_ATTRIBUTION_VMAX = 0.0005715


def grid_to_ego(info, mmp):
    # Canvas affine matrix: model-grid metres -> replay ego metres.
    if mmp:
        return [1., 0., 0., 1., 0., 0.]
    cam = info['cams']['CAM_FRONT']
    r_ego = Quaternion(info['ego2global_rotation']).rotation_matrix
    r_cam = Quaternion(cam['ego2global_rotation']).rotation_matrix
    rot = r_ego.T @ r_cam
    trans = r_ego.T @ (np.asarray(cam['ego2global_translation']) - info['ego2global_translation'])
    return [rot[0,0], rot[1,0], rot[0,1], rot[1,1], trans[0], trans[1]]


def predict_frame(model, batch, info, index, mmp):
    """Reuse one visual forward and one planning forward for trajectories and both gradients."""
    metas = batch['img_metas'] if mmp else batch['img_metas'][0]
    images = batch['img_inputs'] if mmp else batch['img_inputs'][0]
    if metas[0]['index'] != index or bool(metas[0]['start_of_sequence']) != (not info['prev']):
        raise ValueError(f'帧索引或场景起点不匹配: {index}')
    with torch.no_grad():
        features = model.extract_img_bev_feat(images, metas)
    bev = features['img_bev_feat'][0].detach().requires_grad_(True)
    if mmp:
        pred = model.planner_head(bev, batch['mmp_command'])
        selected = pred['selected'][0]
        proposals = pred['layers'][-1]['traj'][0].detach().cpu().tolist()
    else:
        cmd = batch['gt_ego_fut_cmd'][0]
        pred = model.planner_head(dict(img_bev_feat=[bev]), batch['gt_ego_lcf_feat'][0], cmd, img_metas=metas)
        selected = pred['ego_fut_preds'][0, int(cmd[0].argmax())].cumsum(0)
        model.planner_head.memory_traj = model.planner_head.memory_traj.detach()
        proposals = []
    path = selected.detach().cpu().tolist()
    if np.shape(path) != (6,2) or not np.isfinite(path).all():
        raise ValueError(f'选轨数据无效: {index}')
    if mmp and (np.shape(proposals) != (32,6,2) or path not in proposals):
        raise ValueError(f'候选数据无效: {index}')
    raw = waypoint_attributions(bev, selected).mean(1).astype('<f4', copy=False)
    if raw.shape != (2,128,128) or not np.isfinite(raw).all():
        raise ValueError(f'归因数据无效: {index}')
    frame = dict(index=index, token=info['token'], gridToEgo=grid_to_ego(info,mmp),
                 raw=base64.b64encode(raw.tobytes()).decode('ascii'))
    return path, proposals, frame


def predict_frame_e2e(model, x, info, index, selected_index=None):
    """Attribute coordinates of the chosen proposal, with its discrete index held fixed.

    This includes the GTRS generator path; it is not a gradient of the scorer's argmax.
    """
    with torch.no_grad():
        bev = model.encode_bev(x)
    bev = bev.detach().requires_grad_(True)
    out = model.planner_head(bev, x['ego_status'], x['command'])
    model_idx = int(out['selected'][0].item())
    sel_idx = model_idx if selected_index is None else int(selected_index)
    if not 0 <= sel_idx < 64:
        raise ValueError(f'选轨索引无效: {index}: {sel_idx}')
    selected = out['layers'][-1]['traj'][0, sel_idx]
    proposals = out['layers'][-1]['traj'][0].detach().cpu().tolist()
    q_probs = out['z_safe'][0, sel_idx].sigmoid().detach().cpu().tolist()
    path = selected.detach().cpu().tolist()
    if np.shape(path) != (6, 2) or not np.isfinite(path).all():
        raise ValueError(f'选轨数据无效: {index}')
    if np.shape(proposals) != (64, 6, 2) or not np.isfinite(proposals).all():
        raise ValueError(f'候选数据无效: {index}')
    if path != proposals[sel_idx] or np.shape(q_probs) != (6,) or not np.isfinite(q_probs).all():
        raise ValueError(f'选轨索引或质量概率无效: {index}')
    raw = waypoint_attributions(bev, selected).mean(1).astype('<f4', copy=False)
    if raw.shape != (2, 128, 128) or not np.isfinite(raw).all():
        raise ValueError(f'归因数据无效: {index}')
    frame = dict(index=index, token=info['token'], selectedIndex=sel_idx, modelSelectedIndex=model_idx,
                 gridToEgo=[1., 0., 0., 1., 0., 0.],
                 raw=base64.b64encode(raw.tobytes()).decode('ascii'))
    return path, proposals, sel_idx, q_probs, frame


def save_attribution(job, scene, frames, cfg, identity):
    navsim = identity.get('dataset') == 'NAVSIM'
    if navsim or isinstance(cfg, dict) and cfg.get('arch_version') in E2E_ARCHITECTURES:
        gc = cfg['grid_config']
        extent = [*gc['x'][:2], *gc['y'][:2]]
        vmax = E2E_ATTRIBUTION_VMAX
    else:
        mmp = cfg.model.type == 'BEVPlannerFBMMP'
        extent = [*cfg.grid_config.x[:2], *cfg.grid_config.y[:2]]
        # Fixed raw-amplitude colour limits from the corresponding reports.
        vmax = 0.0022278159880079335 if mmp else 0.001
    data = dict(frames=frames, shape=[2,128,128], extent=extent, vmax=vmax,
                method='mean of ' + ('eight' if navsim else 'six') + ' waypoint-wise channel L2 norms of BEV * gradient',
                checkpoint=identity['checkpoint_sha256'], model=identity.get('model', Path(identity['config']).name), scene=scene,
                weight_key=identity.get('weight_key', 'state_dict'),
                target='selected proposal coordinates; discrete selection held fixed')
    if navsim:
        data.update(dataset='NAVSIM', generator_sha256=identity.get('generator_sha256'))
    dest = job/'attribution'/f'{scene}.json.gz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f'.gz.{os.getpid()}.tmp')
    try:
        with gzip.open(tmp, 'wt', compresslevel=4, encoding='utf-8') as stream:
            json.dump(data, stream, separators=(',',':'), allow_nan=False)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def compute(job, scene):
    rows = json.loads((job/'predictions'/f'{scene}.json').read_text())
    identity = json.loads(next(job.glob('identity-*.json')).read_text())
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    initialize_guard(expected_count=1)
    torch.cuda.set_device(0)
    if is_e2e_config(identity['config']):
        return compute_e2e(job, scene, rows, identity)
    cfg = load_config(identity['config'])
    if cfg.pretty_text != identity['resolved_config'] or digest(identity['checkpoint']) != identity['checkpoint_sha256']:
        raise ValueError('配置或权重与本次推理记录不一致')
    if identity.get('input_sha256') and identity['input_sha256'] != replay_inputs():
        raise ValueError('代码或标注与本次推理记录不一致')
    mmp = cfg.model.type == 'BEVPlannerFBMMP'
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ds = build_dataset(dict(cfg.data.test, test_mode=True)) if mmp else planning_dataset(cfg)
    model = build_model(cfg.model)
    cp = torch.load(identity['checkpoint'], map_location='cpu', weights_only=False)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in cp['state_dict'].items()}, strict=True)
    del cp
    model.do_history = True
    model.requires_grad_(False).eval().cuda()
    frames = []
    previous = ''
    for row in rows:
        i = row['index']
        info = ds.data_infos[i]
        if info['token'] != row['token'] or info['prev'] != previous or info['scene_name'] != scene:
            raise ValueError('场景顺序或 token 不一致')
        previous = info['token']
        batch = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        path, _, frame = predict_frame(model, batch, info, i, mmp)
        error = float(np.abs(np.asarray(path)-row['conditions']['normal']).max())
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f'选轨复核失败 index={i}, error={error} m')
        frame['pathError'] = error
        frames.append(frame)
    if not frames or ds.data_infos[rows[-1]['index']]['next']:
        raise ValueError('所选场景缺少末帧')
    save_attribution(job, scene, frames, cfg, identity)
    print(scene, len(frames), 'frames, maximum path error', max(f['pathError'] for f in frames), flush=True)


def compute_e2e(job, scene, rows, identity):
    from env.runtime import ROOT
    from env.e2e.nuscenes_data import NuScenesE2EDataset
    from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner
    from torch.utils.data import DataLoader, Subset

    cfg = json.loads(Path(identity['config']).read_text())
    cache = Path(identity.get('e2e_cache') or json.loads((job / 'job.json').read_text())['e2e_cache'])
    if json.dumps(cfg, sort_keys=True) != identity['resolved_config'] or digest(identity['checkpoint']) != identity['checkpoint_sha256']:
        raise ValueError('配置或权重与本次推理记录不一致')
    if identity.get('input_sha256') and identity['input_sha256'] != replay_inputs(cache):
        raise ValueError('代码、标注或锚点与本次推理记录不一致')
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    ds = NuScenesE2EDataset(ROOT / 'data/nuscenes', cache, split='val',
                           history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    model = NuScenesE2EPlanner(identity['config'], torch.from_numpy(np.load(cache / 'anchors_64_disp.npy')))
    cp = torch.load(identity['checkpoint'], map_location='cpu', weights_only=True)
    key = validate_e2e_checkpoint(cp, cfg, identity['weight_key'])
    model.load_state_dict(cp[key], strict=True)
    del cp
    model.requires_grad_(False).eval().cuda()
    frames, previous = [], ''
    loader = DataLoader(Subset(ds, [r['index'] for r in rows]), batch_size=1, num_workers=2, prefetch_factor=1)
    for row, (x, _) in zip(rows, loader, strict=True):
        info = ds.infos[row['index']]
        if info['token'] != row['token'] or info['prev'] != previous or info['scene_name'] != scene:
            raise ValueError('场景顺序或 token 不一致')
        previous = info['token']
        x = {k: v.cuda(non_blocking=True) for k, v in x.items()}
        # Repeated PPU visual forwards vary slightly before the head, and near-tied
        # scores can change argmax. Attribute the saved proposal, never silently
        # switch the target. Require bounded coordinate/probability drift as well
        # as exact source/config/checkpoint/annotation identities above.
        path, proposals, _, quality, frame = predict_frame_e2e(
            model, x, info, row['index'], selected_index=row['selected_index'])
        errors = dict(
            selected_m=float(np.max(np.abs(np.asarray(path) - row['conditions']['normal']))),
            proposals_m=float(np.max(np.abs(np.asarray(proposals) - row['proposals']))),
            quality_probability=float(np.max(np.abs(np.asarray(quality) - row['quality_probs']))))
        limits = dict(selected_m=.005, proposals_m=.05, quality_probability=.002)
        if any(not np.isfinite(value) or value > limits[key] for key, value in errors.items()):
            raise ValueError(f'选轨/候选/质量复核失败 index={row["index"]}, errors={errors}')
        frame['pathError'] = errors['selected_m']
        frame['recomputeErrors'] = errors
        frame['recomputeLimits'] = limits
        frames.append(frame)
    if not frames or ds.infos[rows[-1]['index']]['next']:
        raise ValueError('所选场景缺少末帧')
    save_attribution(job, scene, frames, cfg, identity)
    print(scene, len(frames), 'frames, maximum output error', max(f['pathError'] for f in frames), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--scene', required=True)
    args = parser.parse_args()
    compute(args.job, args.scene)
