"""Frozen per-image depth and batched DINOv3, shared by cache creation and navtest."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time
import zlib

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from env.e2e.listwise_cache import immutable_json
from env.e2e.v3_data import manifest
from env.e2e.v5b_common import (WORK, SPLITS, config, gate_indices, read, require_units, save,
                                 setup, sha, verify_device_nodes, verify_proofs)
from env.navsim.data import CAMERAS as NAVSIM_CAMERAS, NavtrainDataset

CAMERAS = ('CAM_F0', 'CAM_L0', 'CAM_L1', 'CAM_L2', 'CAM_R0', 'CAM_R1', 'CAM_R2', 'CAM_B0')
if tuple(c.upper() for c in NAVSIM_CAMERAS) != CAMERAS:
    raise ValueError('NAVSIM rig order changed')
CACHE = WORK/'cache'
SCHEMA = {
    'dino_feat': ((8, 16, 28, 384), np.float16),
    'dp_feat': ((8, 16, 28, 384), np.float16),
    'depth_shell': ((8, 64, 112), np.float16),
    'ego_xyz': ((8, 16, 28, 3), np.float16),
    'valid_mask': ((8, 16, 28), np.bool_),
    'ego2cam': ((8, 4, 4), np.float32),
    'K': ((8, 3, 3), np.float32),
}


def check_raw(frame):
    if not np.array_equal(frame['lidar2ego'], np.eye(4)) or set(frame['cams']) != set(CAMERAS):
        raise ValueError('Non-identity lidar2ego or incomplete rig')


def audit_log(job):
    """SQLite drops lidar2ego. Join back to raw current frames, before building any cache."""
    uri, log, wanted = job
    raw = (Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(log+'.pkl')).read_bytes()
    found = set()
    db = sqlite3.connect(uri, uri=True)
    for frame in pickle.loads(raw):
        token = frame['token']
        if token not in wanted:
            continue
        if token in found or frame['log_name'] != log:
            raise ValueError('Non-unique or misplaced frame')
        found.add(token)
        check_raw(frame)
        blob, = db.execute('SELECT data FROM scenes WHERE rowid=?', (wanted[token],)).fetchone()
        history, _ = pickle.loads(zlib.decompress(blob))
        cams = history[-1]['cams']
        if len(history) != 4 or set(cams) != set(CAMERAS):
            raise ValueError('Incomplete indexed frame')
        for name in CAMERAS:
            a, b = cams[name], frame['cams'][name]
            if any(not np.array_equal(a[key], b[key]) for key in (
                    'data_path', 'cam_intrinsic', 'sensor2lidar_rotation', 'sensor2lidar_translation', 'distortion')):
                raise ValueError(f'Camera join failed: {token} {name}')
    db.close()
    if found != wanted.keys():
        raise ValueError(f'Raw frame coverage failure in {log}')
    return log, hashlib.sha256(raw).hexdigest()


def data_identity(cfg):
    return dict(index=sha(cfg['index']), manifests={s: sha(Path(cfg['manifests'])/f'{s}_manifest.json')
                                                   for s in SPLITS})


def audit_raw(cfg):
    uri = Path(cfg['index']).resolve().as_uri()+'?mode=ro&immutable=1'
    db = sqlite3.connect(uri, uri=True)
    logs = defaultdict(dict)
    for split in SPLITS:
        rows = manifest(cfg['manifests'], split)
        pairs = db.execute('SELECT rowid,token FROM scenes WHERE split=? ORDER BY rowid', (split,))
        for (rowid, token), row in zip(pairs, rows, strict=True):
            if token != row['token']:
                raise ValueError('SQLite order changed')
            logs[row['log']][token] = rowid
    db.close()
    jobs = [(uri, log, wanted) for log, wanted in logs.items()]
    with ProcessPoolExecutor(max_workers=10) as pool:
        hashes = dict(pool.map(audit_log, jobs))
    if len(hashes) != 1192 or sum(map(len, logs.values())) != 103288:
        raise ValueError('Missing logs')
    result = dict(**data_identity(cfg), raw=hashes, frames=103288, cameras=826304, split=SPLITS)
    save(WORK/'raw_audit.json', result)
    return result


def teacher_modules():
    paths = ['work_dirs/v5a_runtime/packages', 'temp/v5a/ml-depth-pro-2-main/src']
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ['HF_HUB_OFFLINE'] = '1'
    import timm
    import depth_pro_2
    if timm.__version__ != '1.0.27':
        raise ValueError('Unexpected timm')
    return timm, depth_pro_2


def cache_identity(cfg):
    data = data_identity(cfg)
    raw = read(WORK/'raw_audit.json')
    if any(raw[k] != v for k, v in data.items()) or raw['frames'] != 103288 or len(raw['raw']) != 1192:
        raise ValueError('Missing or stale calibration audit')
    spec = cfg['teachers']
    for name in ('dinov3', 'depthpro2'):
        if sha(spec[name]) != spec[name+'_sha256']:
            raise ValueError(f'Invalid teacher: {name}')
    data.update(teachers=spec, cameras=list(CAMERAS), code=sha(__file__),
                raw_audit=sha(WORK/'raw_audit.json'), common=sha('env/e2e/v5b_common.py'),
                torch=str(torch.__version__), opencv=cv2.__version__)
    for module in teacher_modules():
        files = sorted(Path(module.__file__).parent.rglob('*.py'))
        data[module.__name__] = hashlib.sha256(''.join(map(sha, files)).encode()).hexdigest()
    return data


@lru_cache(maxsize=48)
def rectify(intrinsic, distortion):
    k = np.asarray(intrinsic).reshape(3, 3)
    return cv2.initUndistortRectifyMap(k, np.asarray(distortion), None, k, (1920, 1080), cv2.CV_16SC2)


def images(blobs, frame):
    if set(frame['cams']) != set(CAMERAS):
        raise ValueError('Incomplete NAVSIM rig')
    rgb, ks, poses = [], [], []
    for name in CAMERAS:
        cam = frame['cams'][name]
        image = cv2.imread(str(blobs/cam['data_path']))
        if image is None or image.shape != (1080, 1920, 3) or image.dtype != np.uint8:
            raise ValueError(cam['data_path'])
        k = np.asarray(cam['cam_intrinsic'], np.float64)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0., 0., 1.])):
            raise ValueError('Unexpected pinhole calibration')
        maps = rectify(tuple(k.ravel()), tuple(np.ravel(cam['distortion'])))
        rgb.append(cv2.cvtColor(cv2.remap(image, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB))
        pose = np.eye(4)
        pose[:3, :3] = cam['sensor2lidar_rotation']
        pose[:3, 3] = cam['sensor2lidar_translation']
        ks.append(k)
        poses.append(pose)
    return rgb, np.stack(ks), np.stack(poses)


def area_weights(length, cells, patches):
    """Overlap in integer units of 1/cells native pixel. Patch 67 covers only [1072,1080)."""
    starts = torch.arange(cells)[:, None]*length
    left = torch.arange(patches)[None, :]*16*cells
    overlap = (torch.minimum(starts+length, left+16*cells) - torch.maximum(starts, left)).clamp_min(0)
    if not torch.all(overlap.sum(1) == length):
        raise ValueError('Incomplete native area')
    weights = overlap.double()/length
    # Absorb sub-ULP rounding in a fully covered patch. Keep fractional boundary weights exact.
    for row in weights:
        if row.sum() != 1:
            for j in torch.where(row == row.max())[0]:
                center = row[j].clone()
                row[j] += 1.-row.sum()
                if row.sum() == 1:
                    break
                row[j] = center
    return weights


class AreaProjection(nn.Module):
    """Apply W_h @ tokens @ W_w.T without rounding geometric weights to TF32."""
    def __init__(self):
        super().__init__()
        for name, length, cells, patches in (('h', 1080, 16, 68), ('w', 1920, 28, 120)):
            matrix = area_weights(length, cells, patches)
            self.register_buffer('W_'+name, matrix)
            # Each target row spans at most six source patches. Store the same
            # matrix in band form, in exact integer units of 1/cells native pixel.
            start = (torch.arange(cells)*length//(16*cells)).clamp_max(patches-6)
            index = start[:, None]+torch.arange(6)
            weights = (matrix.gather(1, index)*length).round().float()
            if not torch.all(weights.sum(1) == length):
                raise ValueError('Truncated area projection')
            self.register_buffer('index_'+name, index.flatten())
            self.register_buffer('area_'+name, weights[:, :, None, None])

    def forward(self, tokens):
        src = tokens.reshape(68, 120, 384).float()
        rows = src.index_select(0, self.index_h).reshape(16, 6, 120, 384)
        rows = (rows*self.area_h).sum(1)/1080.
        cols = rows.transpose(0, 1).index_select(0, self.index_w).reshape(28, 6, 16, 384)
        return ((cols*self.area_w).sum(1)/1920.).transpose(0, 1)


def boundaries(length, count):
    # Assign each native pixel by its centre, consistently with nearest grid_sample.
    return (2*np.arange(count+1)*length + count) // (2*count)


Y, X = boundaries(1080, 64), boundaries(1920, 112)


def median_shell(depth):
    if depth.shape != (8, 1080, 1920) or np.isnan(depth).any() or (depth < 0).any():
        raise ValueError('Invalid dense depth')
    out = np.empty((8, 64, 112), np.float32)
    # Group identical tile sizes, without overlapping bins, interpolation or padded samples.
    for height in np.unique(np.diff(Y)):
        rows = np.flatnonzero(np.diff(Y) == height)
        for width in np.unique(np.diff(X)):
            cols = np.flatnonzero(np.diff(X) == width)
            yi = Y[rows, None]+np.arange(height)
            xi = X[cols, None]+np.arange(width)
            patches = depth[:, yi[:, None, :, None], xi[None, :, None, :]]
            patches = patches.reshape(8, len(rows), len(cols), -1)
            out[:, rows[:, None], cols] = np.median(patches, axis=-1, overwrite_input=True)
    # Apple emits +inf for sky. Encode unavailable and FP16-unrepresentable returns as zero.
    out[~np.isfinite(out) | (out > np.finfo(np.float16).max)] = 0.
    return out


def global_points(shell, k, cam2ego):
    blocks = shell.reshape(8, 16, 4, 28, 4).transpose(0, 1, 3, 2, 4).reshape(8, 16, 28, 16)
    good = np.isfinite(blocks) & (blocks >= .5) & (blocks <= 150.)
    order = np.argsort(np.where(good, blocks, np.inf), axis=-1, kind='stable')
    # Fourth nearest valid return, capped at the available count for a sparse block.
    count = good.sum(-1)
    idx = np.take_along_axis(order, np.clip(count-1, 0, 3)[..., None], -1)[..., 0]
    d = np.where(count > 0, np.take_along_axis(blocks, idx[..., None], -1)[..., 0], 0.)
    r = np.arange(16)[None, :, None]*4 + idx//4
    c = np.arange(28)[None, None, :]*4 + idx%4
    pixels = np.stack(((X[c]+X[c+1]-1)*.5, (Y[r]+Y[r+1]-1)*.5, np.ones_like(d)), -1)
    rays = pixels.reshape(8, -1, 3) @ np.linalg.inv(k).transpose(0, 2, 1)
    xyz = ((rays*d.reshape(8, -1, 1)) @ cam2ego[:, :3, :3].transpose(0, 2, 1)
           + cam2ego[:, None, :3, 3]).reshape(8, 16, 28, 3)
    x, y, z = np.moveaxis(xyz, -1, 0)
    valid = ((count > 0) & (d >= .5) & (d <= 150.) & np.isfinite(xyz).all(-1)
             & (x >= -40.) & (x <= 150.) & (np.abs(y) <= 60.) & (z >= -2.) & (z <= 4.5))
    xyz[~valid] = 0.
    return xyz.astype(np.float16), valid


def validate(data):
    if set(data) != set(SCHEMA):
        raise ValueError('Wrong cache fields')
    for key, (shape, dtype) in SCHEMA.items():
        arr = data[key]
        if arr.shape != shape or arr.dtype != dtype or not np.isfinite(arr).all():
            raise ValueError(f'Invalid {key}: {arr.shape}, {arr.dtype}')
    if (not data['valid_mask'].any() or data['ego_xyz'][~data['valid_mask']].any()
            or np.any(data['depth_shell'] < 0)):
        raise ValueError('Invalid frame geometry')
    return data


def frame_path(split, token):
    if split not in SPLITS or len(token) != 16 or any(c not in '0123456789abcdef' for c in token):
        raise ValueError('Invalid sample key')
    return CACHE/split/token[:2]/(token+'.npz')


def load_frame(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f'Checksum mismatch: {path}')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return validate(dict(archive))


def write_frame(path, data):
    validate(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **data)
    digest = sha(tmp)
    tmp.replace(path)
    return digest


class FrozenDualTeacherExtractor(nn.Module):
    """Only DINO batches unrelated cameras. Depth Pro always receives exactly one photo."""
    def __init__(self, spec, device):
        super().__init__()
        timm, dp = teacher_modules()
        from safetensors.torch import load_file
        self.dino = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False,
                                      num_classes=0, dynamic_img_size=True)
        preset = asdict(dp.PRESETS['depthpro2-s'])
        self.depth = dp.DepthPro2(**{k: preset[k] for k in (
            'backbone_preset', 'reassembled_blocks', 'cross_frame_blocks', 'dims_reassemble',
            'dim_decoder')}, fov=False, precision=torch.bfloat16)
        for model, key in ((self.dino, 'dinov3'), (self.depth, 'depthpro2')):
            if sha(spec[key]) != spec[key+'_sha256']:
                raise ValueError(f'Invalid {key} weights')
            model.load_state_dict(load_file(spec[key]), strict=True)
        if (self.depth.encoder.reassembled_blocks[-1] != 11 or self.dino.num_prefix_tokens != 5
                or self.depth.encoder.num_prefix_tokens != 5):
            raise ValueError('Unexpected encoder')
        self.align = AreaProjection()
        self.batch_size = spec['dino_batch_images']//8
        self.device = device
        self.to(device).eval().requires_grad_(False)

    def depth_one(self, image, fx):
        from depth_pro_2.network.encoder import autocast_for
        if image.shape != (3, 1080, 1920) or self.depth.fov is not None:
            raise ValueError('Expected one full-size rectified photo and measured focal length')
        # Same padding, autocast, crop and optical-axis conversion as DepthPro2.infer.
        padded = F.pad(image[None], (0, 0, 0, 8), mode='replicate')
        with autocast_for(image.device, self.depth.precision)():
            features, grid = self.depth.encoder.encode(padded)
        if grid != (68, 120) or features[-1].shape != (1, 8160, 384):
            raise ValueError('Unexpected block 11 shape')
        aligned = self.align(features[-1])
        inverse = self.depth.decode_frame(features, grid)[0, 0, :1080, :1920]
        return aligned, inverse.new_tensor(float(fx))/(1920*inverse)

    @torch.no_grad()
    def forward(self, rigs):
        from depth_pro_2.model import to_normalized_tensor
        if not 0 < len(rigs) <= self.batch_size or self.training or self.depth.training or self.dino.training:
            raise RuntimeError('Invalid teacher batch or training mode')
        inputs = []
        for rgb, k, poses in rigs:
            if len(rgb) != 8 or k.shape != (8, 3, 3) or poses.shape != (8, 4, 4):
                raise ValueError('Incomplete rig')
            inputs.append(torch.stack([to_normalized_tensor(im, self.device) for im in rgb]))
        resized = F.interpolate(torch.cat(inputs), (512, 896), mode='bicubic', align_corners=False)
        tokens = self.dino.forward_features(resized)[:, self.dino.num_prefix_tokens:]
        maps = tokens.transpose(1, 2).reshape(len(rigs)*8, 384, 32, 56)
        dino = F.avg_pool2d(maps, kernel_size=2, stride=2).permute(0, 2, 3, 1)
        dino = dino.reshape(len(rigs), 8, 16, 28, 384).half().cpu().numpy()
        results = []
        for images_i, (_, k, poses), appearance in zip(inputs, rigs, dino, strict=True):
            dp, depth = zip(*(self.depth_one(im, ki[0, 0]) for im, ki in zip(images_i, k, strict=True)))
            results.append((appearance, torch.stack(dp).half().cpu().numpy(),
                            torch.stack(depth).float().cpu().numpy(), k, poses))
        return results


def pack(appearance, dp, depth, k, poses):
    # Quantize once so the global and local geometry refer to the same depth returns.
    shell = median_shell(depth).astype(np.float16)
    xyz, valid = global_points(shell.astype(np.float32), k, poses)
    return validate(dict(dino_feat=appearance, dp_feat=dp, depth_shell=shell, ego_xyz=xyz,
                         valid_mask=valid, ego2cam=np.linalg.inv(poses).astype(np.float32),
                         K=k.astype(np.float32)))


def extract_frames(teacher, blobs, frames):
    """Bounded CPU preprocessing and median workers; deterministic frame order on every rank."""
    cv2.setNumThreads(1)
    source = iter(frames)
    with ThreadPoolExecutor(max_workers=4) as readers, ThreadPoolExecutor(max_workers=3) as post:
        def load_batch():
            batch = []
            for _ in range(teacher.batch_size):
                frame = next(source, None)
                if frame is None:
                    break
                batch.append(readers.submit(images, blobs, frame))
            return batch
        batch = load_batch()
        pending = deque()
        while batch:
            rigs = [f.result() for f in batch]
            batch = load_batch()
            for result in teacher(rigs):
                pending.append(post.submit(pack, *result))
            while len(pending) > teacher.batch_size:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def build_shard(teacher, cfg, split, stage, rank):
    rows = manifest(cfg['manifests'], split)
    ds = NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], split)
    ids = gate_indices() if stage == 'gate' else list(range(len(rows)))
    local = ids[rank::4]
    shard = CACHE/f'{stage}_{split}_{rank}.jsonl'
    known = {}
    if stage == 'full' and split == 'train':
        gate = read(CACHE/'gate_train.json')
        if gate['binding'] != sha(CACHE/'identity.json') or [r['index'] for r in gate['records']] != gate_indices():
            raise ValueError('Invalid gate reuse')
        known.update({r['index']: r for r in gate['records']})
    if shard.exists():
        for line in shard.read_text().splitlines():
            item = json.loads(line)
            if item['index'] in known:
                raise ValueError('Duplicate cache entry')
            known[item['index']] = item
    todo = []
    for i in local:
        if i in known:
            r = known[i]
            if r['token'] != rows[i]['token'] or r['kept'] <= 0:
                raise ValueError('Cache index mismatch')
            load_frame(frame_path(split, r['token']), r['sha256'])
        else:
            todo.append(i)

    def frames():
        for i in todo:
            token, hist, _ = ds.record(i)
            if token != rows[i]['token'] or len(hist) != 4:
                raise ValueError('SQLite sample drift')
            yield hist[-1]

    started = time.monotonic()
    with shard.open('a', buffering=1) as log:
        for j, (i, packed) in enumerate(zip(todo, extract_frames(teacher, ds.blobs, frames()), strict=True), 1):
            token = rows[i]['token']
            path = frame_path(split, token)
            digest = write_frame(path, packed)
            if stage == 'gate':
                restored = load_frame(path, digest)
                if not all(np.array_equal(v, restored[k]) for k, v in packed.items()):
                    raise ValueError('Frame round-trip failure')
            r = dict(index=i, token=token, sha256=digest, kept=int(packed['valid_mask'].sum()))
            known[i] = r
            log.write(json.dumps(r, allow_nan=False)+'\n')
            peak = torch.cuda.max_memory_allocated()/2**30
            if peak >= cfg['peak_gib']:
                raise MemoryError('Teacher peak exceeds 85 GiB')
            if j == 1 or j % (25 if stage == 'gate' else 200) == 0 or j == len(todo):
                print(rank, split, j, len(todo), time.monotonic()-started, peak, flush=True)
    duration = time.monotonic()-started
    replay = None
    if stage == 'gate':
        # Same microbatch as the stored sample. No optimizer steps or extra training rows.
        sample = [ds.record(i)[1][-1] for i in local[:teacher.batch_size]]
        first = known[local[0]]
        offline = load_frame(frame_path(split, first['token']), first['sha256'])
        online = next(extract_frames(teacher, ds.blobs, sample))
        replay = {k: float(np.abs(online[k].astype('f')-offline[k].astype('f')).max()) for k in SCHEMA}
        if max(replay.values()) >= 1.e-3:
            raise ValueError(f'Online/cache drift: {replay}')
    return dict(records=[known[i] for i in local], generated=len(todo), reused=len(local)-len(todo),
                seconds=duration, online_max_error=replay)


def build(path, stage):
    import torch.distributed as dist
    cfg = config(path)
    require_units(path)
    if stage == 'full':
        from env.e2e.v5b_train import require_gate
        require_gate(path)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('gloo', timeout=timedelta(hours=6))
    binding = cache_identity(cfg)
    if rank == 0:
        immutable_json(CACHE/'identity.json', binding)
    dist.barrier()
    if read(CACHE/'identity.json') != binding:
        raise ValueError('Cache identity drift')
    teacher = FrozenDualTeacherExtractor(cfg['teachers'], device)
    source = torch.ones((1, 8160, 384), device=device)
    proof['area_constant_error'] = float((teacher.align(source)-1.).abs().max())
    if proof['area_constant_error'] != 0.:
        raise ValueError('Area projection failed to preserve a constant map')
    del source
    for split in (('train',) if stage == 'gate' else SPLITS):
        name = f'{stage}_{split}'
        part = build_shard(teacher, cfg, split, stage, rank)
        proof['online_max_error'] = part['online_max_error']
        proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
        save(CACHE/f'{name}_{rank}.json', dict(**part, proof=proof))
        dist.barrier()
        if rank == 0:
            parts = [read(CACHE/f'{name}_{i}.json') for i in range(4)]
            peers = [p['proof'] for p in parts]
            by_id = {r['index']: r for p in parts for r in p['records']}
            rows = manifest(cfg['manifests'], split)
            ids = gate_indices() if stage == 'gate' else list(range(len(rows)))
            if (not verify_proofs(peers) or len(by_id) != len(ids)
                    or sum(len(p['records']) for p in parts) != len(ids)
                    or any(by_id[i]['token'] != rows[i]['token'] or by_id[i]['kept'] <= 0 for i in ids)):
                raise ValueError('Incomplete or invalid cache')
            summary = dict(binding=sha(CACHE/'identity.json'), devices=peers,
                           generated=sum(p['generated'] for p in parts), reused=sum(p['reused'] for p in parts),
                           seconds=max(p['seconds'] for p in parts))
            print(name, summary, flush=True)
            save(CACHE/f'{name}.json', dict(**summary, records=[by_id[i] for i in ids]))
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--stage', choices=('gate', 'full'), required=True)
    args = p.parse_args()
    build(args.config, args.stage)

