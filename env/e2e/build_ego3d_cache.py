"""Frozen single-image teachers. Only the eight current rectified cameras enter V5-A."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from env.e2e.v3_data import manifest, read, save, sha
from env.navsim.data import NavtrainDataset, CAMERAS as NAVSIM_CAMERAS
from env.navsim.device_guard import verify_device_nodes

CAMERAS = tuple(name.upper() for name in NAVSIM_CAMERAS)
FRONT = [CAMERAS.index(name) for name in ('CAM_F0', 'CAM_L0', 'CAM_R0')]
if CAMERAS != ('CAM_F0', 'CAM_L0', 'CAM_L1', 'CAM_L2', 'CAM_R0', 'CAM_R1', 'CAM_R2', 'CAM_B0'):
    raise ValueError('Expected the full NAVSIM rig in V4 order')
N = len(CAMERAS)
GRID = (16, 28)
LIMIT = len(CAMERAS) * GRID[0] * GRID[1]
DIM = 384


def scale_intrinsics(k, original_hw, target_hw):
    """Pixel-center convention for cv2.resize, including a possible skew."""
    sy, sx = np.divide(target_hw, original_hw)
    return np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]]) @ k


def boundaries(length, count):
    if length < count:
        raise ValueError('Depth map too small')
    return np.arange(count + 1) * length // count


def pool_depth_quantile_and_backproject(depth, k, cam2ego):
    """Disjoint integer bins cover every native pixel, even at 1080 x 1920."""
    n, h, w = depth.shape
    if np.isnan(depth).any() or (depth < 0).any():
        raise FloatingPointError('Invalid teacher depth')
    y, x = boundaries(h, GRID[0]), boundaries(w, GRID[1])
    pooled = np.empty((n, *GRID), np.float32)
    # Apple emits +inf at infinity. Avoid inf - inf in linear quantile interpolation.
    for i, (top, bottom) in enumerate(zip(y, y[1:])):
        for width in np.unique(np.diff(x)):
            cols = np.flatnonzero(np.diff(x) == width)
            indices = x[cols, None] + np.arange(width)
            patches = depth[:, top:bottom, indices].transpose(0, 2, 1, 3).reshape(n, len(cols), -1)
            lo, r = divmod(patches.shape[-1] - 1, 4)
            hi = lo + int(r > 0)
            values = np.partition(patches, (lo, hi), axis=-1)
            a, b = values[..., lo], values[..., hi]
            pooled[:, i, cols] = a if not r else (1-r/4)*a + (r/4)*b
    u, v = np.meshgrid((x[1:]+x[:-1]-1)/2, (y[1:]+y[:-1]-1)/2)
    pixels = np.stack((u, v, np.ones_like(u)), -1).reshape(-1, 3)
    rays = pixels @ np.linalg.inv(k).transpose(0, 2, 1)
    finite = np.isfinite(pooled)
    cam = rays * np.where(finite, pooled, 0).reshape(n, -1, 1)
    rot = cam2ego[:, :3, :3]
    origin = cam2ego[:, None, :3, 3]
    xyz = cam @ rot.transpose(0, 2, 1) + origin
    uvw = ((xyz - origin) @ rot) @ k.transpose(0, 2, 1)
    usable = (pooled.reshape(n, -1) >= .5) & finite.reshape(n, -1)
    uv = uvw[usable]
    err = np.abs(uv[:, :2]/uv[:, 2:] - np.broadcast_to(pixels, uvw.shape)[usable, :2]).max(initial=0)
    if not np.isfinite(err) or err > .01:
        raise ValueError(f'Reprojection error {err} px')
    return xyz.reshape(n, *GRID, 3), pooled, float(err)


def filter_and_pack_frame_tokens(features, xyz, depth):
    if features.shape != (N, *GRID, DIM) or not np.isfinite(features).all():
        raise ValueError('Invalid DINO grid')
    mask = ((depth >= .5) & (depth <= 150.) & (xyz[..., 2] <= 4.5)
            & np.isfinite(xyz).all(-1)).reshape(-1)
    pos = xyz.reshape(LIMIT, 3).copy()
    pos[~mask] = 0.
    feat = features.reshape(LIMIT, DIM).astype(np.float16)
    pos = pos.astype(np.float16)
    if not np.isfinite(feat).all() or not np.isfinite(pos).all():
        raise FloatingPointError('FP16 cache overflow')
    far = mask & (depth.ravel() >= 80.)
    stats = dict(kept=int(mask.sum()), far=int(far.sum()), front_far=int(far.reshape(N, -1)[FRONT].sum()),
                 per_camera=mask.reshape(N, -1).sum(1).tolist(),
                 quantization_m=float(np.abs(pos[mask] - xyz.reshape(-1, 3)[mask]).max(initial=0)))
    return dict(dino_feat=feat, ego_xyz=pos, valid_mask=mask), stats


@lru_cache(maxsize=24)
def rectify(hw, intrinsic, distortion):
    k = np.asarray(intrinsic).reshape(3, 3)
    return cv2.initUndistortRectifyMap(k, np.asarray(distortion), None, k, hw[::-1], cv2.CV_16SC2)


def images(blobs, frame):
    rgb, ks, poses = [], [], []
    for name in CAMERAS:
        cam = frame['cams'][name]
        image = cv2.imread(str(blobs / cam['data_path']))
        if image is None or image.shape[:2] != (1080, 1920):
            raise ValueError(cam['data_path'])
        k = np.array(cam['cam_intrinsic'], dtype=np.float64)
        maps = rectify(image.shape[:2], tuple(k.ravel()), tuple(np.ravel(cam['distortion'])))
        rgb.append(cv2.cvtColor(cv2.remap(image, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB))
        ks.append(scale_intrinsics(k, image.shape[:2], rgb[-1].shape[:2]))
        pose = np.eye(4)
        pose[:3, :3] = cam['sensor2lidar_rotation']
        pose[:3, 3] = cam['sensor2lidar_translation']
        poses.append(pose)
    return rgb, np.stack(ks), np.stack(poses)


class FrozenDualTeacherExtractor(nn.Module):
    def __init__(self, spec, device):
        super().__init__()
        import timm
        import depth_pro_2
        from safetensors.torch import load_file
        self.hw = tuple(spec['dino_hw'])
        self.dino = timm.create_model('vit_small_patch16_dinov3.lvd1689m',
                                      pretrained=False, num_classes=0, dynamic_img_size=True)
        self.dino.load_state_dict(load_file(spec['dinov3']), strict=True)
        preset = asdict(depth_pro_2.PRESETS['depthpro2-s'])
        self.depth = depth_pro_2.DepthPro2(**{key: preset[key] for key in (
            'backbone_preset', 'reassembled_blocks', 'cross_frame_blocks', 'dims_reassemble',
            'dim_decoder')}, fov=False, precision=torch.bfloat16)
        self.depth.load_state_dict(load_file(spec['depthpro2']), strict=True)
        self.to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def forward(self, rgb, k, poses):
        from depth_pro_2.model import to_normalized_tensor
        if self.training or self.dino.training or self.depth.training:
            raise RuntimeError('Frozen teachers must be in eval mode')
        batch = torch.stack([to_normalized_tensor(im, self.device) for im in rgb])
        # Depth Pro interprets a 4-D input as a video with a single focal length.
        dense = torch.stack([self.depth.infer(im, f_px=float(ki[0, 0]))['depth']
                             for im, ki in zip(batch, k, strict=True)])
        if dense.shape != (N, *rgb[0].shape[:2]):
            raise ValueError(dense.shape)
        inp = F.interpolate(batch, self.hw, mode='bicubic', align_corners=False)
        patches = self.dino.forward_features(inp)[:, self.dino.num_prefix_tokens:]
        fmap = patches.transpose(1, 2).reshape(N, DIM, self.hw[0]//16, self.hw[1]//16)
        features = F.adaptive_avg_pool2d(fmap, GRID).permute(0, 2, 3, 1).cpu().numpy()
        xyz, depth, error = pool_depth_quantile_and_backproject(dense.float().cpu().numpy(), k, poses)
        packed, stats = filter_and_pack_frame_tokens(features, xyz, depth)
        stats.update(reproject_px=error, f_px=k[:, 0, 0].tolist())
        return packed, stats

def cache_identity(cfg):
    spec = cfg['teachers']
    for key in ('depthpro2', 'dinov3'):
        if sha(spec[key]) != spec[key + '_sha256']:
            raise ValueError(f'{key} weights changed')
    return dict(teachers=spec, cameras=list(CAMERAS), index=sha(cfg['index']), code=sha(__file__),
                manifests={s: sha(Path(cfg['manifests']) / f'{s}_manifest.json') for s in ('train', 'val')})


def frame_path(root, split, token):
    return root / split / token[:2] / (token + '.npz')


def load_frame(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Cache checksum mismatch {path}')
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    for key, shape, dtype in [('valid_mask', (LIMIT,), np.bool_), ('ego_xyz', (LIMIT, 3), np.float16),
                              ('dino_feat', (LIMIT, DIM), np.float16)]:
        if data[key].shape != shape or data[key].dtype != dtype:
            raise ValueError(f'Cache schema mismatch {path} {key}')
    return data


def sample_indices(length):
    return np.random.default_rng(0).permutation(length)[:100].tolist()


def summarize(records):
    out = {}
    for key in ('kept', 'far', 'front_far'):
        values = np.array([r[key] for r in records])
        out[key] = dict(min=int(values.min()), median=float(np.median(values)), max=int(values.max()),
                        mean=float(values.mean()), total=int(values.sum()), frames=int((values > 0).sum()))
    out['max_reproject_px'] = max(r['reproject_px'] for r in records)
    out['max_quantization_m'] = max(r['quantization_m'] for r in records)
    out['cameras'] = list(CAMERAS)
    out['per_camera_mean'] = np.mean([r['per_camera'] for r in records], axis=0).tolist()
    return out


def build(config, stage):
    import sys
    import torch.distributed as dist
    from datetime import timedelta
    from env.e2e.v5a_common import setup

    cfg = read(config)
    work = Path(cfg['work_dir'])
    root = work / 'cache'
    if stage == 'full':
        from env.e2e.v5a_train import require_gate
        require_gate(config)
    sys.path[:0] = ['work_dirs/v5a_runtime/packages', 'temp/v5a/ml-depth-pro-2-main/src']
    os.environ['HF_HUB_OFFLINE'] = '1'
    device, proof = setup()
    rank = device.index
    if int(os.environ['WORLD_SIZE']) != 4:
        raise RuntimeError('Need four workers')
    dist.init_process_group('gloo', timeout=timedelta(hours=3))
    identity = cache_identity(cfg)
    import timm
    import depth_pro_2
    for mod in (timm, depth_pro_2):
        path = Path(mod.__file__).parent
        identity[mod.__name__] = hashlib.sha256(''.join(sha(f) for f in sorted(path.rglob('*.py'))).encode()).hexdigest()
    binding = root / 'identity.json'
    if rank == 0 and not binding.exists():
        save(binding, identity)
    dist.barrier()
    if read(binding) != identity:
        raise ValueError('Cache identity drift')
    teacher = FrozenDualTeacherExtractor(cfg['teachers'], device)
    started = time.monotonic()
    for split in (('train',) if stage == 'sample' else ('train', 'val')):
        ds = NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], split)
        rows = manifest(cfg['manifests'], split)
        indices = sample_indices(len(ds)) if stage == 'sample' else list(range(len(ds)))
        shard = root / f'{stage}_{split}_{rank}.jsonl'
        done = {}
        if shard.exists():
            for line in shard.read_text().splitlines():
                r = json.loads(line)
                done[r['index']] = r
        if stage == 'full' and split == 'train':
            sampled = read(root/'sample_train.json')['records']
            done.update({r['index']: r for r in sampled})
        records = []
        with shard.open('a', buffering=1) as log:
            for j, i in enumerate(indices[rank::4]):
                token = rows[i]['token']
                path = frame_path(root, split, token)
                if i in done:
                    r = done[i]
                    if r['token'] != token or r['sha256'] != sha(path):
                        raise ValueError(f'Invalid existing file {path}')
                else:
                    tok, history, _ = ds.record(i)
                    if tok != token:
                        raise ValueError('Scene mismatch')
                    packed, stats = teacher(*images(ds.blobs, history[-1]))
                    path.parent.mkdir(exist_ok=True, parents=True)
                    temp = path.with_suffix('.tmp.npz')
                    np.savez(temp, **packed)
                    temp.replace(path)
                    r = dict(index=i, token=token, sha256=sha(path), **stats)
                    if stage == 'sample':
                        actual = load_frame(path, r['sha256'])
                        if not all(np.array_equal(v, actual[k]) for k, v in packed.items()):
                            raise ValueError('Failed cache round trip')
                    log.write(json.dumps(r, allow_nan=False)+'\n')
                records.append(r)
                if j % (5 if stage == 'sample' else 100) == 0:
                    print(rank, split, j+1, len(indices[rank::4]), r['kept'], time.monotonic()-started, flush=True)
        proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
        save(root / f'{stage}_{split}_{rank}.json', dict(proof=proof, records=records))
        dist.barrier()
        if rank == 0:
            results = [read(root / f'{stage}_{split}_{i}.json') for i in range(4)]
            all_rows = [r for part in results for r in part['records']]
            by_id = {r['index']: r for r in all_rows}
            if len(by_id) != len(indices) or len(all_rows) != len(indices):
                raise ValueError('Duplicate or missing frames')
            ordered = [by_id[i] for i in indices]
            if any(r['token'] != rows[i]['token'] or r['kept'] == 0 for i, r in zip(indices, ordered)):
                raise ValueError('Empty or misaligned frame')
            summary = summarize(ordered)
            save(root / f'{stage}_{split}.json', dict(binding=sha(binding), stats=summary,
                 devices=[p['proof'] for p in results], records=ordered))
            print(json.dumps(summary), flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=('sample', 'full'), required=True)
    args = parser.parse_args()
    build(args.config, args.stage)
