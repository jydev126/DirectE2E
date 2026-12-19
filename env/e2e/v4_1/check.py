"""CPU acceptance: production row reads, replay parity and frozen V4 Ep8 candidate audit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np
import torch

from . import losses, replay, migration
from .data import V41Dataset, collate_labels
from .heads import navsim_v4_planner_head as old
from .io import ROOT, read, save, sha

EPOCH = Path('eval_results/e2e/navsim_v4_kinematic/epoch_8')


def tf32_interpolate(expr, weight, x, einsum=torch.einsum):
    # Same CPU reconstruction convention as the P0 audit.
    def tf32(a):
        return ((a.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)
    return einsum(expr, tf32(weight), tf32(x))


@torch.no_grad()
def audit(ids):
    counts = Counter()
    bike = old.KinematicBicycle()
    for j in range(0,len(ids),4):
        idx = ids[j:j+4]
        y = collate_labels([VAL.labels(i, torch.zeros(8,3)) for i in idx])
        ego = torch.from_numpy(FROZEN['ego'][idx])
        with patch.object(torch, 'einsum', tf32_interpolate):
            layer = bike(torch.from_numpy(FROZEN['z_control'][idx]),ego[:,0])
        layer['traj_8'] = torch.from_numpy(FROZEN['poses'][idx])
        new = losses.geometric_targets(layer,y,ego).numpy()
        old_sdf = []
        for row in VAL.rows[idx]:
            k = row//256
            if k not in SHARDS:
                SHARDS[k] = np.load(LEGACY/'shards'/f'{k:04d}.npy', mmap_mode='r')
            old_sdf.append(SHARDS[k][row%256])
        old_labels = dict(y, sdf=torch.from_numpy(np.stack(old_sdf)))
        old_dist, old_mask = migration.road_distance(layer['traj_20'], old_labels)
        old_r = (~((old_dist<0)&old_mask).any((2,3))).numpy()
        incomplete = (~old_mask.all((2,3))).numpy()
        previous = FROZEN['y'][idx]
        sel = FROZEN['selected'][idx]
        counts['old_partial_or_missing'] += int(incomplete.sum())
        counts['old_R_cpu_disagreement'] += int((old_r != previous[...,0]).sum())
        changes = new[...,0] != old_r
        counts['R_changed_on_old_partial'] += int((changes & incomplete).sum())
        counts['R_changed_on_old_covered'] += int((changes & ~incomplete).sum())
        if changes.any():
            # Reuse the exact old sampling coordinates on a crop of the enlarged
            # raster to separate raster changes from FP32 grid normalization.
            crop = dict(y, sdf=y['sdf'][:,96:384,:384])
            crop_d, _ = migration.road_distance(layer['traj_20'], crop)
            crop_r = (~((crop_d<0)&old_mask).any((2,3))).numpy()
            counts['R_changed_raster'] += int((changes & (old_r != crop_r)).sum())
            counts['R_changed_sampler'] += int((changes & (old_r == crop_r)).sum())
            delta = (crop_d - old_dist).abs().flatten(2).amax(2).numpy()
            counts['R_changed_delta_over_quarter_m'] += int((changes & (delta > .25)).sum())
        counts['frames'] += len(idx)
        counts['candidates'] += new.shape[0]*new.shape[1]
        counts['unobserved'] += int((new[...,0] < 0).sum())
        for i,name in enumerate(('R','C','H')):
            for a,b in ((1,0),(0,1)):
                change = (previous[...,i] == a) & (new[...,i] == b)
                key = f'{name}_{a}_to_{b}'
                counts[key] += int(change.sum())
                counts[key+'_selected'] += int(change[np.arange(len(idx)),sel].sum())
        # Verify that the other two channels are unchanged when using the old
        # boxes, regardless of reconstruction differences in the 20 road poses.
        rows = VAL.rows[idx]
        before = dict(y, future_boxes=torch.from_numpy(OLD_BOX[rows]),
                      future_valid=torch.from_numpy(OLD_VALID[rows]))
        before_y = losses.geometric_targets(layer,before,ego).numpy()
        np.testing.assert_array_equal(before_y[...,1:], previous[...,1:])
        assert (new[...,1:] <= before_y[...,1:]).all()
        assert np.array_equal(new[...,0],before_y[...,0])
        _,mask = losses.road_distance(layer['traj_20'],y)
        counts['partial_or_missing'] += int((~mask.all((2,3))).sum())
    return counts


def compare(split,ds):
    records = read(ROOT/(split+'_manifest.json'))['records']
    targets = np.load(ROOT/'targets.npy',mmap_mode='r')
    for i in (0,len(ds)//2,len(ds)-1):
        tok,_,target = ds.record(i)
        assert tok == ds.tokens[i]
        np.testing.assert_allclose(target, targets[ds.rows[i]], atol=1e-5)
        y = ds.labels(i,torch.from_numpy(target))
        path = Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(records[i]['log']+'.pkl')
        with path.open('rb') as f:
            frames = pickle.load(f)
        j = next(j for j,r in enumerate(frames) if r['token']==tok)
        live = replay.labels(frames[j:j+9])
        for key,value in live.items():
            np.testing.assert_array_equal(y[key].numpy(),value)
        for k in ('pseudo','pseudo_valid','sample_weight'):
            np.testing.assert_array_equal(y[k].numpy(),np.load(ROOT/(k+'.npy'),mmap_mode='r')[ds.rows[i]])
    if split == 'train':
        x, labels = ds[0]
        assert torch.isfinite(x['images']).all() and torch.isfinite(labels['gt_depth']).all()
        y = collate_labels([labels, ds[1][1]])
        # Fixed controls and logits only. No network, optimizer, weight update or training step.
        layer = old.KinematicBicycle()(torch.zeros(2,64,8,2), torch.tensor([5.,10.]))
        pred = dict(layers=[layer]*3, traj_8_init=layer['traj_8'], z_safe=torch.zeros(2,64,3),
                    z_im=torch.zeros(2,64))
        terms = losses.generation_losses(pred,y)
        terms['scorer'] = losses.scorer_loss(pred,y,torch.tensor([[5.,0.],[10.,0.]]))
        assert all(torch.isfinite(v) for v in terms.values())
        print('real batch', list(y['future_boxes'].shape), {k:float(v) for k,v in terms.items()})
    ds.db.close()
    ds.db = None
    print(split,'first/middle/last rows agree with replay')


def main(args):
    global VAL, FROZEN, OLD_BOX, OLD_VALID, LEGACY, SHARDS
    torch.set_num_threads(1)
    VAL = V41Dataset({},'val')
    compare('train',V41Dataset({},'train'))
    compare('val',VAL)
    # This comparison alone uses historical targets. V41Dataset never reads those.
    from .migration import SOURCE as cfg
    LEGACY, SHARDS = Path(cfg['road_cache']), {}
    OLD_BOX, OLD_VALID = [np.load(Path(cfg['cache'])/(name+'.npy'), mmap_mode='r')
                          for name in ('future_boxes','future_valid')]
    # Inspect the full original human trajectory coverage including the four circles.
    poses = torch.from_numpy(np.load(ROOT/'targets.npy'))
    missing = 0
    for batch in poses.split(2048):
        sample = old.gt20(batch)
        circles, _ = losses.body_circles(sample[...,:2], losses.GEOMETRY, sample[...,2])
        x, y = circles.unbind(-1)
        missing += int(((x < -19.875) | (x > 199.875) | (y.abs() > 59.875)).any((1,2)).sum())
    assert missing == 0
    path = EPOCH/'candidates.npz'
    assert sha(path) == read(EPOCH/'geometry.json')['candidates_sha256']
    with np.load(path) as f:
        np.testing.assert_array_equal(f['tokens'],VAL.tokens)
        FROZEN = {k:f[k] for k in ('selected','ego','z_control','poses','y')}
    ids = np.arange(len(VAL)) if args.full else np.linspace(0,len(VAL)-1,32,dtype=int)
    result = Counter()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for n, stats in enumerate(pool.map(audit,[ids[i:i+128] for i in range(0,len(ids),128)])):
            result.update(stats)
            if n % 20 == 0:
                print('checked',result['frames'])
    result['human_outside'] = missing
    print(dict(result))
    output = ROOT.parent/('check_full.json' if args.full else 'check_smoke.json')
    save(output,dict(release=sha(ROOT/'release.json'),source=sha(__file__),counts=dict(result),
                     candidates=sha(path),replay_rows=6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--workers',type=int,default=16)
    main(parser.parse_args())
