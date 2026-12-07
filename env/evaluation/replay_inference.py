"""Fresh normal-input planning inference, publishing each complete val scene."""
import argparse
from functools import partial
import os
from pathlib import Path

import numpy as np
import torch
from mmcv.parallel import collate, scatter
from torch.utils.data import DataLoader, Subset
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from env.evaluation.bev_attribution import planning_dataset
from env.evaluation.replay_attribution import predict_frame, save_attribution
from env.runtime import ROOT, atomic_json, load_config, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--one-scene', action='store_true', help='First full scene of this shard for parity checks')
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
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
                    resolved_config=cfg.pretty_text)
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
