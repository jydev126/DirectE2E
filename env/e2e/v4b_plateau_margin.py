"""Reconstruct V4-B training labels on CPU to separate minimum selection from step error."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from env.e2e.listwise_cache import read, digest, atomic_json
from env.e2e.v4b_plateau import CAL, CFG, EQ, OUT, ROOT, checked_cal, guard
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import KinematicBicycle, road_distance


def tf32(x):
    # Round FP32 operands to ten explicit mantissa bits, preserving exponent range.
    bits = x.contiguous().view(torch.int32)
    return ((bits + 4096) & -8192).view(torch.float32)


def interpolate(eq, w, controls, einsum=torch.einsum):
    assert eq == 'st,bkt->bks'
    return einsum(eq, tf32(w), tf32(controls))


def bias(pred, target, mask):
    sel = mask & np.isfinite(target).all(axis=-1)
    x, y = pred[sel].astype(float), target[sel].astype(float)
    g = y.min(-1)
    m = x.min(-1)
    at_true = x[np.arange(len(x)), y.argmin(-1)]
    optim = m - at_true
    np.testing.assert_allclose((m-g).mean(), (at_true-g).mean()+optim.mean(), atol=1e-12)
    return dict(n=len(x), step_error=float((x-y).mean()), error_at_gt_min=float((at_true-g).mean()),
                min_selection=float(optim.mean()), min_error=float((m-g).mean()), mae=float(abs(m-g).mean()),
                negative=int((m < 0).sum()), negative_single=int(((x < 0).sum(1) == 1).sum()),
                gt_negative=int((g < 0).sum()), q05_50_95=np.quantile(m,[.05,.5,.95]).tolist())


@torch.no_grad()
def main():
    guard()
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    cal = checked_cal()
    path = ROOT/'epoch_7/candidates.npz'
    assert digest(path) == cal['best']['candidates_sha256']
    with np.load(path) as f:
        tokens, pred, yr = f['tokens'], f['road_m_hat'], f['y'][..., 0].astype(bool)
        poses, z, ego = f['poses'], torch.from_numpy(f['z_control']), torch.from_numpy(f['ego'])
        EQ(pred.min(-1), f['road_M_hat'])
    sdf = Path(CFG['road_cache'])
    manifest, ident = read(sdf/'manifest.json'), read(sdf/'identity.json')
    assert manifest['binding'] == digest(sdf/'identity.json') and manifest['passed'] and manifest['complete']
    row_path = Path(CFG['cache'])/'identity.json'
    assert ident['row_identity'] == digest(row_path)
    rows = read(row_path)
    ids = np.flatnonzero(np.array(rows['splits']) == 'val')
    EQ(tokens, np.array(rows['tokens'])[ids])
    assert ident['shard_size'] == 256
    bike = KinematicBicycle()
    target = np.full_like(pred, np.inf)
    matched = np.zeros_like(yr)
    max_position = max_heading = 0.
    for j, k in enumerate(np.unique(ids//256)):
        idx = np.flatnonzero(ids//256 == k)
        base = sdf/'shards'/f'{k:04d}'
        record = manifest['shards'][k]
        assert digest(base.with_suffix('.json')) == record['metadata']
        meta = read(base.with_suffix('.json'))
        assert meta['sha256'] == record['sha256'] == digest(base.with_suffix('.npy'))
        grid = np.load(base.with_suffix('.npy'), mmap_mode='r')
        for start in range(0, len(idx), 64):
            ix = idx[start:start+64]
            local = ids[ix] - meta['start']
            assert np.array(meta['valid'])[local].all()
            labels = dict(sdf=torch.from_numpy(grid[local].astype('f')), has_valid_map=torch.ones(len(ix)))
            # The original GPU run enabled TF32 for both interpolation contractions.
            with patch.object(torch, 'einsum', interpolate):
                state = bike(z[ix], ego[ix, 0])
            delta = state['traj_8'].numpy() - poses[ix]
            max_position = max(max_position, float(abs(delta[..., :2]).max()))
            max_heading = max(max_heading, float(abs(np.arctan2(np.sin(delta[...,2]), np.cos(delta[...,2]))).max()))
            matched[ix] = ((abs(delta[..., :2]).max(axis=(-1,-2)) < .0001) &
                           (abs(np.arctan2(np.sin(delta[...,2]), np.cos(delta[...,2]))).max(-1) < .00001))
            d, ok = road_distance(state['traj_20'], labels)
            minimum = d.masked_fill(~ok, torch.inf).reshape(len(ix),64,10,8).amin(-1)
            target[ix] = torch.where(minimum.isfinite(), minimum.clamp(-2.,2.), minimum).numpy()
        if j % 20 == 0:
            print('SDF shard', j, 'max pose differences', max_position, max_heading)
    g = target.min(-1)
    assert np.isfinite(g).all()
    assert matched.mean() > .99
    flips = ((g >= 0) != yr) & matched
    assert np.max(abs(g[flips]), initial=0) < .0002
    ref = [r['params'] for r in cal['grid']].index(cal['calibrated'])
    with np.load(ROOT/'grid.npz') as f:
        EQ(f['tokens'], tokens)
        sel, dac = f['selected'][:,ref], f['metrics'][:,ref,1]
    keep = np.zeros_like(yr)
    keep[np.arange(len(tokens)),sel] = dac == 1.
    stats = {name:bias(pred,target,mask & matched) for name,mask in {
        'all':np.ones_like(yr), 'geom_valid':g >= 0, 'geom_0_to_25cm':(g >= 0)&(g < .25),
        'geom_25_to_50cm':(g >= .25)&(g < .5), 'geom_ge_50cm':g >= .5,
        'cal_DAC1':keep, 'cal_DAC1_geom_valid':keep & (g >= 0),
        'cal_DAC1_geom_0_to_25cm':keep & (g >= 0)&(g < .25)}.items()}
    assert not torch.cuda.is_initialized()
    result = dict(frames=len(tokens), total=yr.size, incomplete=int((~np.isfinite(target).all(-1)).sum()),
                  max_position=max_position, max_heading=max_heading, label_flips=int(flips.sum()),
                  unmatched=int((~matched).sum()), matched_complete=int((matched & np.isfinite(target).all(-1)).sum()),
                  label_flip_max_m=float(np.max(abs(g[flips]), initial=0)),
                  source=digest(__file__), calibration=digest(CAL), road_manifest=digest(sdf/'manifest.json'),
                  stats=stats)
    atomic_json(OUT/'margin.json', result)
    print(result)


if __name__ == '__main__':
    main()
