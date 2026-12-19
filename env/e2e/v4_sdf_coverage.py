"""CPU coverage audit, no image decoding or trained model. See V4 report §10.5."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import hashlib
from pathlib import Path

import sys
runtime = Path("work_dirs/cuda5090/v4").resolve()
sys.path[:0] = [str(runtime / part) for part in ("native", "devkit", "packages")]
sys.path.extend(str(Path("work_dirs/navsim_runtime", part).resolve()) for part in ("navsim", "nuplan"))

import numpy as np
import torch
from env.e2e.v4_1.geometry import EXTENT, SHAPE, RESOLUTION

from mmdet3d.models.fbbev.planner_head.kinematic_bicycle import KinematicBicycle, latent
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import (
    body_circles, GEOMETRY, gt20, road_distance,
)
from env.e2e.build_v4_control_anchors import samples
from env.navsim.build_road_sdf_v4 import read, sha, save


def counts(poses, verify):
    """Count tracks where at least one of 20 steps violates each boundary."""
    x, y = poses[..., :2].unbind(-1)
    c, _ = body_circles(poses[..., :2], GEOMETRY, poses[..., 2])
    cx, cy = c.unbind(-1)
    old_circle = cx.square() + cy.square() > (50. - GEOMETRY[2])**2
    old_box = (cx < -19.875) | (cx > 51.875) | (cy.abs() > 35.875)
    left, right, bottom, top = EXTENT
    half = RESOLUTION / 2
    side = (cy < bottom+half) | (cy > top-half)
    common = (cx < left+half) | side
    outside = common | (cx > right-half)
    if verify:
        # The returned mask is independent of pixel values. Verify against production.
        _, valid = road_distance(poses, dict(sdf=torch.zeros(len(x), *SHAPE),
                                             has_valid_map=torch.ones(len(x))))
        assert torch.equal(outside, ~valid)
    masks = dict(
        rear_radius50=(x.square()+y.square() > 2500).any(-1),
        rear_x52=((x < -20) | (x >= 52)).any(-1),
        rear_rect52=((x < -20) | (x >= 52) | (y < -36) | (y >= 36)).any(-1),
        rear_rect76=((x < -20) | (x >= 76) | (y < -36) | (y >= 36)).any(-1),
        old_circle=old_circle.any((-2,-1)), old_box=old_box.any((-2,-1)),
        old_union=(old_circle | old_box).any((-2,-1)),
        actual=outside.any((-2,-1)), actual_front=(cx > right-half).any((-2,-1)),
        actual_side=side.any((-2,-1)),
        x100=(common | (cx > 99.875)).any((-2,-1)),
        full_bev=((cx < -51.875) | (cy.abs() > 51.875) | (cx > 99.875)).any((-2,-1)),
    )
    return dict(**{k: v.sum(-1).numpy() for k, v in masks.items()},
                affected_frames=masks['actual'].any(-1).numpy(),
                missing_points=outside.sum((1,2,3)).numpy(),
                missing_steps=outside.any(-1).sum((1,2)).numpy(),
                max_x=cx.amax((1,2,3)).numpy())


def summarize(rows, select, k):
    n = int(select.sum())
    return dict(frames=n, tracks=n*k, steps=n*k*20, points=n*k*80,
                **{key: int(a[select].sum()) for key,a in rows.items() if key != 'max_x'},
                max_x=float(rows['max_x'][select].max()) if n else None)


@torch.inference_mode()
def main():
    cfg = read('configs/e2e/navsim_v4.1l.json')
    root = Path(cfg['road_cache'])
    ident = read(root/'identity.json')
    meta = read(root/'manifest.json')
    assert meta['passed'] and meta['complete'] and meta['binding'] == sha(root/'identity.json')
    assert meta['stats']['all']['valid'] == meta['frames'] == 103288
    assert ident['index_sha256'] == sha(cfg['index']) and ident['extent'] == list(EXTENT)
    fit = read(Path(cfg['control_anchors']).parent/'fit.json')
    assert fit['sha256'] == sha(cfg['control_anchors'])
    with np.load(cfg['control_anchors']) as f:
        z = latent(torch.from_numpy(f['anchors']))
    assert z.shape == (64,8,2)
    bike = KinematicBicycle()
    collected = []
    for split in ('train','val'):
        path = Path(cfg['manifests'])/f'{split}_manifest.json'
        assert sha(path) == ident['manifests'][split]
        _, speed, gt = samples(cfg,split)
        if split == 'train':
            assert hashlib.sha256(speed.tobytes()+gt.tobytes()).hexdigest() == fit['train_data_sha256']
        print(split, len(gt), flush=True)
        for i in range(0,len(gt),256):
            vx = torch.from_numpy(speed[i:i+256,0])
            target = gt20(torch.from_numpy(gt[i:i+256]))[:,None]
            candidate = bike(z.expand(len(vx),-1,-1,-1),vx)['traj_20']
            assert torch.isfinite(candidate).all()
            collected.append((vx.numpy(),counts(target,i==0),counts(candidate,i==0)))
    vx = np.concatenate([row[0] for row in collected])
    assert len(vx) == 103288
    train = np.arange(len(vx)) < 85109
    result = dict(anchors=fit['sha256'], road=meta['binding'], index=ident['index_sha256'],
                  manifests=ident['manifests'], script=sha(__file__), torch=torch.__version__)
    for i,(name,k) in enumerate([('gt',1),('anchors64',64)],1):
        data = {key:np.concatenate([r[i][key] for r in collected]) for key in collected[0][i]}
        result[name] = {}
        for split,sel in [('all',np.ones_like(train)),('train',train),('val',~train)]:
            result[name][split] = {group:summarize(data,sel & mask,k) for group,mask in [
                ('all',np.ones_like(train)),('vx_lt10',vx<10),('vx10_15',(vx>=10)&(vx<15)),
                ('vx15_18',(vx>=15)&(vx<18)),('vx_ge18',vx>=18)]}
        print(name, result[name]['all'],flush=True)
    save(Path(cfg['eval_dir'])/'sdf_coverage.json',result)


if __name__ == '__main__':
    main()
