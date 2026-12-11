"""Fresh normal-input planning inference, publishing each complete val scene."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import torch
from mmcv.parallel import collate, scatter
from torch.utils.data import DataLoader, Subset
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from env.evaluation.bev_attribution import planning_dataset
from env.evaluation.replay_attribution import (
    predict_frame,
    predict_frame_e2e,
    save_attribution,
)
from env.evaluation.replay_contract import is_e2e_config, replay_inputs, validate_e2e_checkpoint
from env.navsim.device_guard import initialize_guard
from env.runtime import ROOT, atomic_json, load_config, digest


def _run_e2e(args):
    from env.e2e.nuscenes_data import NuScenesE2EDataset
    from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner

    cfg = json.loads(args.config.read_text())
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    ds = NuScenesE2EDataset(
        ROOT / 'data/nuscenes',
        args.e2e_cache,
        split='val',
        history_frames=cfg['history_frames'],
        cameras=cfg['cameras'],
    )
    assert len(ds) == 6019
    starts = np.asarray(ds.infos.starts, dtype=bool)
    scene_ids = np.cumsum(starts) - 1
    groups = np.unique(scene_ids)
    assert len(groups) == 150
    shard = groups[args.rank::args.shards]
    indices = np.flatnonzero(np.isin(scene_ids, shard[:1] if args.one_scene else shard)).tolist()

    anchors = torch.from_numpy(np.load(args.e2e_cache / 'anchors_64_disp.npy'))
    model = NuScenesE2EPlanner(args.config, anchors)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    key = validate_e2e_checkpoint(ckpt, cfg, args.weight_key)
    model.load_state_dict(ckpt[key], strict=True)
    del ckpt
    model.requires_grad_(False).cuda().eval()

    args.out.mkdir(parents=True, exist_ok=True)
    identity = dict(
        config=str(args.config),
        model=args.model_name or args.config.name,
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=digest(args.checkpoint),
        weight_key=key,
        e2e_cache=str(args.e2e_cache.resolve()),
        input_sha256=replay_inputs(args.e2e_cache),
        resolved_config=json.dumps(cfg, sort_keys=True),
    )
    atomic_json(args.out / f'identity-{args.rank}.json', identity)

    loader = DataLoader(Subset(ds, indices), batch_size=1, num_workers=2, prefetch_factor=1)
    batch_rows, heat_frames = [], []
    for index, (x, _) in zip(indices, loader, strict=True):
        x = {k: v.cuda(non_blocking=True) for k, v in x.items()}
        info = ds.infos[index]
        previous = batch_rows[-1]['token'] if batch_rows else ''
        if info['prev'] != previous:
            raise ValueError(f'场景顺序错误: {index}')
        selected, proposals, sel_idx, q_probs, heat = predict_frame_e2e(model, x, info, index)
        heat_frames.append(heat)
        batch_rows.append(
            dict(
                index=index,
                token=info['token'],
                scene_token=info['scene_token'],
                scene=info['scene_name'],
                location=info['map_location'],
                gt=np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6].tolist(),
                valid_mask=np.asarray(info['gt_ego_fut_masks'][:6], bool).tolist(),
                proposals=proposals,
                selected_index=sel_idx,
                quality_probs=q_probs,
                conditions=dict(normal=selected),
            )
        )
        if not info['next']:
            scene = info['scene_name']
            save_attribution(args.out, scene, heat_frames, cfg, identity)
            atomic_json(args.out / 'predictions' / (scene + '.json'), batch_rows)
            batch_rows, heat_frames = [], []
    if batch_rows or heat_frames:
        raise ValueError('分片未覆盖完整场景')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--weight-key', default='state_dict')
    parser.add_argument('--model-name', help='Display config name when loading a saved training config')
    parser.add_argument('--e2e-cache', type=Path, default=Path('work_dirs/e2e/nuscenes_cache'))
    parser.add_argument('--one-scene', action='store_true', help='First full scene of this shard for parity checks')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.shards < 1 or not 0 <= args.rank < args.shards:
        parser.error('--rank 必须在 [0, --shards) 内')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / f'identity-{args.rank}.json').exists():
        raise FileExistsError('该分片已有推理记录，请使用新的输出目录')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    proof = initialize_guard(expected_count=1)
    torch.cuda.set_device(0)
    atomic_json(args.out / f'device-{args.rank}.json', proof)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if is_e2e_config(args.config):
        return _run_e2e(args)
    cfg = load_config(args.config)
    mmp = cfg.model.type == 'BEVPlannerFBMMP'
    if mmp:
        ds = build_dataset(dict(cfg.data.test, test_mode=True))
    else:
        ds = planning_dataset(cfg)
    groups = np.unique(ds.flag)
    assert len(ds) == 6019 and len(groups) == 150
    shard = groups[args.rank::args.shards]
    indices = np.flatnonzero(np.isin(ds.flag, shard[:1] if args.one_scene else shard)).tolist()
    model = build_model(cfg.model)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in ckpt['state_dict'].items()}, strict=True)
    del ckpt
    model.do_history = True
    model.requires_grad_(False).cuda().eval()
    args.out.mkdir(parents=True, exist_ok=True)
    identity = dict(config=str(args.config), checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
                    resolved_config=cfg.pretty_text, input_sha256=replay_inputs(), model=args.model_name or args.config.name)
    atomic_json(args.out/f'identity-{args.rank}.json', identity)
    loader = DataLoader(Subset(ds, indices), batch_size=1, num_workers=2,
                        collate_fn=partial(collate, samples_per_gpu=1), prefetch_factor=1)
    batch_rows, heat_frames = [], []
    for index, batch in zip(indices, loader, strict=True):
        data = scatter(batch, [0])[0]
        info = ds.data_infos[index]
        previous = batch_rows[-1]['token'] if batch_rows else ''
        if info['prev'] != previous:
            raise ValueError(f'场景顺序错误: {index}')
        selected, proposals, heat = predict_frame(model, data, info, index, mmp)
        heat_frames.append(heat)
        batch_rows.append(dict(index=index, token=info['token'], scene_token=info['scene_token'],
                               scene=info['scene_name'], location=info['map_location'],
                               gt=np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6].tolist(),
                               valid_mask=np.asarray(info['gt_ego_fut_masks'][:6],bool).tolist(),
                               proposals=proposals, conditions=dict(normal=selected)))
        if not info['next']:
            scene = info['scene_name']
            save_attribution(args.out, scene, heat_frames, cfg, identity)
            # The scene appears in the API only after both files are committed.
            atomic_json(args.out/'predictions'/(scene+'.json'), batch_rows)
            batch_rows, heat_frames = [], []
    if batch_rows or heat_frames:
        raise ValueError('分片未覆盖完整场景')


if __name__ == '__main__':
    main()
