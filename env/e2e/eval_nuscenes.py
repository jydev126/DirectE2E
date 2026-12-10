"""Save all proposal outputs and per-sample nuScenes validation metrics, sharded over guarded PPUs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from env.e2e.nuscenes_data import NuScenesE2EDataset
from env.e2e.train_nuscenes import _move
from env.navsim.device_guard import initialize_guard
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner
from mmdet3d.models.fbbev.planner_head.mmp_geometry import lane_direction_compliance, safety_geometry


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0, help='Per-rank sample limit for preflight only')
    a = p.parse_args()
    rank, world = int(os.environ.get('LOCAL_RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    proof = initialize_guard()
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    cfg = json.loads(a.config.read_text())
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    torch.set_num_threads(4)
    ds = NuScenesE2EDataset(a.data_root, a.cache, split='val', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    indices = list(range(rank, len(ds), world))
    if a.limit:
        indices = indices[:a.limit]
    loader = DataLoader(ds, sampler=indices, batch_size=int(cfg['per_device_batch_size']), num_workers=2, pin_memory=True)
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    ckpt_epoch = int(ckpt['epoch'])
    ckpt_step = int(ckpt['step'])
    assert ckpt_step == int(ckpt['ema_updates']) > 0
    assert ckpt['config'] == cfg
    model = NuScenesE2EPlanner(a.config, torch.from_numpy(np.load(a.cache / 'anchors_64_disp.npy')))
    model.load_state_dict(ckpt['ema'], strict=True)
    del ckpt
    model.to(device).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f'rank{rank}.npz'
    if out.exists():
        raise FileExistsError(out)
    rows = {}
    def add(key, value):
        rows.setdefault(key, []).append(value.detach().cpu().numpy())
    with torch.no_grad():
        for batch_no, batch in enumerate(loader):
            x, y = _move(batch, device)
            o = model(x, return_details=True)
            poses, valid = o['poses'], y['fut_valid'].bool()
            geo = safety_geometry(poses[:, None, :, :2], valid, y['future_boxes'], y['future_valid'], y['sdf'], y['has_valid_map'], exempt_stopped=False, path_heading=poses[:, None, :, 2])
            ddc = lane_direction_compliance(poses[:, None, :, :2], valid, y['lane_dir'], y['has_valid_map'])
            for key in ('poses', 'z_safe', 'z_im', 'score', 'selected'):
                add(key, o[key])
            for i, layer in enumerate(o['layers']):
                for key in ('disp', 'traj', 'heading'):
                    add(f'layer{i}_{key}', layer[key])
            add('target', y['target']); add('valid', valid)
            for key in ('nc', 'dac', 'dac_valid'):
                add(key, geo[key][:, 0])
            for key in ('ddc', 'ddc_valid'):
                add(key, ddc[key][:, 0])
            if batch_no % 25 == 0:
                print(f'rank={rank} samples={min((batch_no+1)*int(cfg["per_device_batch_size"]),len(indices))}/{len(indices)}', flush=True)
    data = {k: np.concatenate(v) for k, v in rows.items()}
    data['index'] = np.asarray(indices)
    data['token'] = np.asarray([ds.tokens[i] for i in indices])
    assert all(len(v) == len(indices) for v in data.values())
    for k, v in data.items():
        if np.issubdtype(v.dtype, np.number):
            assert np.isfinite(v).all(), k
    with out.open('xb') as f:
        np.savez_compressed(f, **data)
    (a.out / f'rank{rank}.json').write_text(json.dumps(dict(checkpoint_sha256=digest(a.checkpoint), config_sha256=digest(a.config), epoch=ckpt_epoch, step=ckpt_step, samples=len(indices), device_proof=proof), indent=2) + '\n')
    print(f'rank={rank} done', flush=True)


if __name__ == '__main__':
    main()
