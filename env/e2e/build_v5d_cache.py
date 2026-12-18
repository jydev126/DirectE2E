"""Integer-aligned V5-D frozen teacher features. Never write to a V5-B path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F

from env.e2e import build_v5b_cache as old
from env.e2e.listwise_cache import immutable_json
from env.e2e.v3_data import manifest
from env.e2e.v5d_common import (CACHE, SPLITS, WORK, config, gate_indices, read, require_units, save,
                                setup, sha, verify_device_nodes, verify_proofs)
from env.navsim.data import NavtrainDataset


SCHEMA = dict(dino_fine=(8, 36, 64, 384), dp_dpt_fine=(8, 36, 64, 64),
              dp_coarse=(8, 18, 32, 384), depth_shell=(8, 2, 72, 128),
              ego2cam=(8, 4, 4), K=(8, 3, 3))
LANES = 4


def cache_identity(cfg):
    # Recheck raw-camera join, SQLite, manifests, frozen weights and imported teacher sources.
    info = old.cache_identity(cfg)
    info.update(extractor=sha(__file__), precision='DINO FP32, DepthPro2 native BF16 / FP32 head',
                schema={k: list(v) for k, v in SCHEMA.items()})
    return info


def depth_statistics(depth):
    """Nearest-rank floor(n/10), one-based (rank 22 for 225); ordinary valid median."""
    if depth.shape[-2:] != (1080, 1920):
        raise ValueError('Only native unpadded depth is supported')
    tiles = depth.reshape(*depth.shape[:-2], 72, 15, 128, 15).transpose(-3, -2).flatten(-2)
    valid = (tiles > .5) & (tiles < 150.)
    count = valid.sum(-1, keepdim=True)
    values = tiles.masked_fill(~valid, torch.inf).sort(-1).values
    lo = values.gather(-1, ((count-1)//2).clamp_min(0))
    med = (lo + values.gather(-1, count//2))*.5
    near = values.gather(-1, (count//10-1).clamp_min(0))
    shell = torch.cat((med, near), -1).movedim(-1, -3).half()
    ok = (shell[..., 0, :, :] < 150.) & (shell[..., 1, :, :] > .5)
    return torch.where(ok.unsqueeze(-3), shell, 0.)


def coarse_weights():
    return old.area_weights(1080, 18, 68).float(), old.area_weights(1920, 32, 120).float()


def area_project(tokens, wh, ww):
    # Exact pixel overlaps include only 8 pixels of the last 16-pixel row. No TF32.
    src = tokens.reshape(68, 120, 384).float()
    rows = torch.mm(wh, src.flatten(1)).view(18, 120, 384)
    return torch.mm(ww, rows.transpose(0, 1).flatten(1)).view(32, 18, 384).transpose(0, 1)


class FrozenDualTeacherExtractor(old.FrozenDualTeacherExtractor):
    def __init__(self, spec, device):
        super().__init__(spec, device)
        self.wh, self.ww = (x.to(device) for x in coarse_weights())

    def depth_one(self, image, fx):
        from depth_pro_2.network.encoder import autocast_for
        padded = F.pad(image[None], (0, 0, 0, 8), mode='replicate')
        with autocast_for(image.device, self.depth.precision)():
            features, grid = self.depth.encoder.encode(padded)
            decoded = self.depth.decoder(self.depth.encoder.reassemble_tokens(features, grid))
        if grid != (68, 120) or features[-1].shape != (1, 8160, 384) or decoded.shape != (1, 64, 544, 960):
            raise ValueError('Unexpected Depth Pro 2-S encoding')
        decoded = decoded.float()
        inverse = self.depth.head(decoded)[0, 0, :1080, :1920]
        dense = float(fx)/(1920.*inverse)
        fine = F.avg_pool2d(decoded[:, :, :540], 15, stride=15)[0].permute(1, 2, 0)
        return fine.half(), area_project(features[-1], self.wh, self.ww).half(), depth_statistics(dense)

    @torch.no_grad()
    def forward(self, rigs):
        from depth_pro_2.model import to_normalized_tensor
        if self.training or not 0 < len(rigs) <= self.batch_size:
            raise ValueError('Frozen extraction requires an inference batch')
        inputs = [torch.stack([to_normalized_tensor(im, self.device) for im in rgb]) for rgb, _, _ in rigs]
        resized = F.interpolate(torch.cat(inputs), (576, 1024), mode='bicubic', align_corners=False)
        tokens = self.dino.forward_features(resized)[:, self.dino.num_prefix_tokens:]
        dino = tokens.reshape(len(rigs), 8, 36, 64, 384).half().cpu().numpy()
        packed = []
        for batch, (_, k, poses), appearance in zip(inputs, rigs, dino, strict=True):
            features = [self.depth_one(x, ki[0, 0]) for x, ki in zip(batch, k, strict=True)]
            fine, coarse, shell = (torch.stack(v).cpu().numpy() for v in zip(*features))
            packed.append(dict(dino_fine=appearance, dp_dpt_fine=fine, dp_coarse=coarse,
                               depth_shell=shell, ego2cam=np.linalg.inv(poses).astype('f'), K=k.astype('f')))
        return packed


def extract_frames(teacher, blobs, frames):
    cv2.setNumThreads(1)
    it = iter(frames)
    with ThreadPoolExecutor(max_workers=3) as pool:
        def batch():
            return [pool.submit(old.images, blobs, frame) for _ in range(teacher.batch_size)
                    if (frame := next(it, None)) is not None]
        pending = batch()
        while pending:
            rigs = [f.result() for f in pending]
            pending = batch()
            yield from teacher(rigs)


def frame_path(split, token):
    return CACHE/old.frame_path(split, token).relative_to(old.CACHE)


def validate(data):
    if data.keys() != SCHEMA.keys():
        raise ValueError('Unexpected V5-D cache fields')
    for key, shape in SCHEMA.items():
        dtype = np.float32 if key in ('K', 'ego2cam') else np.float16
        if data[key].shape != shape or data[key].dtype != dtype:
            raise ValueError(f'Unexpected {key} schema')
    med, near = data['depth_shell'].transpose(1, 0, 2, 3)
    if not np.any(near > .5) or not np.all(((near > .5) & (near <= med) & (med < 150.))
                                          | ((near == 0) & (med == 0))):
        raise ValueError('Invalid V5-D depth shell')
    return data


def load_frame(split, row):
    path = frame_path(split, row['token'])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row['sha256']:
        raise ValueError(f'Cache digest mismatch: {path}')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return validate(dict(archive))


def publish(split, idx, token, data):
    path = frame_path(split, token)
    validate(data)
    for k, arr in data.items():
        if not np.isfinite(arr).all():
            raise ValueError(f'Nonfinite {k} in {token}')
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = io.BytesIO()
    np.savez(payload, **data)
    view = payload.getbuffer()
    tmp = path.with_suffix('.part')
    tmp.write_bytes(view)
    tmp.replace(path)
    row = dict(index=idx, token=token, sha256=hashlib.sha256(view).hexdigest(), bytes=len(view))
    return row


def tasks(cfg, split, stage, lane_id):
    rows = manifest(cfg['manifests'], split)
    gate = set(gate_indices())
    ids = gate_indices() if stage == 'gate' else [
        i for i in range(len(rows)) if split != 'train' or i not in gate]
    return [(i, rows[i]['token']) for i in ids[lane_id::4*LANES]]


def produce(cfg, teacher, split, stage, lane_id):
    ds = NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], split)
    plan = tasks(cfg, split, stage, lane_id)
    shard = CACHE/f'{stage}_{split}_{lane_id}.jsonl'
    previous = [json.loads(line) for line in shard.read_text().splitlines()] if shard.exists() else []
    if [(r['index'], r['token']) for r in previous] != plan[:len(previous)]:
        raise ValueError('Existing cache shard identity mismatch')
    for row in previous:
        if sha(frame_path(split, row['token'])) != row['sha256']:
            raise ValueError('Incomplete previous cache shard')

    def frames(items):
        for idx, expected in items:
            token, history, _ = ds.record(idx)
            if token != expected or len(history) != 4:
                raise ValueError('SQLite / NAVSIM identity mismatch')
            yield history[-1]

    started = time.monotonic()
    todo = plan[len(previous):]
    records = previous.copy()
    with shard.open('a', buffering=1) as log, ThreadPoolExecutor(max_workers=1) as io_pool:
        pending = []
        def commit():
            row = pending.pop(0).result()
            records.append(row)
            log.write(json.dumps(row)+'\n')
            if len(records) == 1 or len(records) % 100 == 0 or len(records) == len(plan):
                print('cache', split, lane_id, len(records), len(plan),
                      round(time.monotonic()-started, 2), flush=True)

        for (idx, token), data in zip(todo, extract_frames(teacher, ds.blobs, frames(todo)), strict=True):
            pending.append(io_pool.submit(publish, split, idx, token, data))
            if len(pending) >= 4:
                commit()
            if torch.cuda.max_memory_reserved()/2**30 >= cfg['peak_gib']/LANES:
                raise MemoryError('Teacher memory budget exceeded')
        while pending:
            commit()
    # Re-run the same first microbatch independently on each worker. Compare bytes, including signed zero.
    replay = 0
    if stage == 'gate':
        first = plan[:teacher.batch_size]
        for row, online in zip(records[:len(first)], extract_frames(teacher, ds.blobs, frames(first)), strict=True):
            offline = load_frame(split, row)
            for key in SCHEMA:
                if online[key].tobytes() != offline[key].tobytes():
                    raise ValueError(f'Online/cache mismatch: {key}')
            replay += 1
    return dict(count=len(records), generated=len(todo), replay=replay, seconds=time.monotonic()-started)


def worker(lane, stage):
    cfg = config()
    device, proof = setup()
    # The frozen teachers keep their native inference kernels. The trainable field uses math SDPA only.
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    proof['math_only'] = not torch.backends.cuda.flash_sdp_enabled()
    lane_id = device.index + 4*lane
    teacher = FrozenDualTeacherExtractor(cfg['teachers'], device)
    if stage == 'gate' and lane == 0:
        # Actual black RGB through both frozen teachers, with the last gate batch's own calibration.
        ds = NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], 'train')
        ids = gate_indices()[device.index::4][-8:]
        for start in range(0, len(ids), teacher.batch_size):
            rigs = []
            for idx in ids[start:start+teacher.batch_size]:
                _, hist, _ = ds.record(idx)
                rgb, k, poses = old.images(ds.blobs, hist[-1])
                rigs.append(([np.zeros_like(im) for im in rgb], k, poses))
            for idx, item in zip(ids[start:start+teacher.batch_size], teacher(rigs), strict=True):
                np.savez(CACHE/f'black_{idx}.npz', **item)
    results = {}
    for split in (['train'] if stage == 'gate' else SPLITS):
        results[split] = produce(cfg, teacher, split, stage, lane_id)
    proof.update(lane=lane, nodes=verify_device_nodes(), peak_gib=torch.cuda.max_memory_reserved()/2**30,
                 teacher_native_sdp=True, results=results)
    save(CACHE/f'{stage}_worker_{lane_id}.json', proof)


def merge(cfg, stage, duration):
    reports = [read(CACHE/f'{stage}_worker_{i}.json') for i in range(4*LANES)]
    for lane in range(LANES):
        group = reports[4*lane:4*lane+4]
        if not verify_proofs(group, teacher=True) or any(p['lane'] != lane for p in group):
            raise RuntimeError('Invalid teacher hardware proof')
    peaks = [sum(p['peak_gib'] for p in reports[i::4]) for i in range(4)]
    if max(peaks) >= cfg['peak_gib']:
        raise MemoryError('Combined teacher memory exceeds limit')
    for split in (['train'] if stage == 'gate' else SPLITS):
        records = [json.loads(line) for i in range(4*LANES)
                   for line in (CACHE/f'{stage}_{split}_{i}.jsonl').read_text().splitlines()]
        generated = sum(p['results'][split]['generated'] for p in reports)
        replay = sum(p['results'][split]['replay'] for p in reports)
        if stage == 'gate' and replay != 4*LANES*(cfg['teachers']['dino_batch_images']//8):
            raise ValueError('Missing online replay')
        if stage == 'full' and split == 'train':
            records.extend(read(CACHE/'gate_train.json')['records'])
        ids = gate_indices() if stage == 'gate' else list(range(SPLITS[split]))
        rows = manifest(cfg['manifests'], split)
        lookup = {r['index']: r for r in records}
        if len(lookup) != len(records) or len(lookup) != len(ids) or any(
                lookup[i]['token'] != rows[i]['token'] for i in ids):
            raise ValueError('Missing or duplicate frame')
        summary = dict(seconds=duration, bytes=sum(r['bytes'] for r in records), generated=generated,
                       replay=replay, binding=sha(CACHE/'identity.json'), peak_reserved_gib=peaks)
        save(CACHE/f'{stage}_{split}.json', dict(**summary, records=[lookup[i] for i in ids]))
        print(stage, split, summary, flush=True)


def build_cache(stage):
    cfg = config()
    require_units()
    if stage == 'full':
        from env.e2e.v5d_train import require_gate
        require_gate()
    dist.init_process_group('gloo', timeout=timedelta(hours=12))
    if dist.get_world_size() != 4:
        raise ValueError('Four local ranks required')
    start = time.monotonic()
    if dist.get_rank() == 0:
        CACHE.mkdir(exist_ok=True, parents=True)
        free = shutil.disk_usage(CACHE).free
        required = (3200 if stage == 'gate' else 103288)*21*2**20
        print('PolarFS available / budget bytes', free, required, flush=True)
        if free < required:
            raise OSError('Insufficient space for uncompressed cache')
        immutable_json(CACHE/'identity.json', cache_identity(cfg))
    dist.barrier()
    torch.multiprocessing.spawn(worker, args=(stage,), nprocs=LANES, join=True)
    dist.barrier()
    if dist.get_rank() == 0:
        merge(cfg, stage, time.monotonic()-start)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['gate', 'full'])
    build_cache(parser.parse_args().stage)
