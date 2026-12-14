"""Replay the cached validation road label on CPU with the original implementation."""
from pathlib import Path
import argparse
import numpy as np
import torch
from env.e2e.listwise_cache import read, digest, atomic_json
from mmdet3d.models.fbbev.planner_head.mmp_geometry import body_circles
from mmdet3d.models.fbbev.planner_head.physical_potential_losses import GEOMETRY, road_distance


def main(a):
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    cfg=read(a.config)
    root=Path(cfg['cache'])
    summary=read(a.val/'val_summary.json')
    assert digest(root/'identity.json')==summary['release']['audit']['cache_identity']
    ident=read(root/'identity.json')
    ids=np.flatnonzero(np.asarray(ident['splits'])=='val')
    p=a.val/f"epoch_{summary['best_epoch']}"/'candidates.npz'
    assert digest(p)==summary['best']['candidates_sha256']
    with np.load(p) as data:
        tokens=data['tokens']
        np.testing.assert_array_equal(tokens,np.array(ident['tokens'])[ids])
        x=torch.from_numpy(data['poses'])
        stored=data['y'][...,0].astype(bool)
    grid=np.load(root/'sdf.npy',mmap_mode='r')
    valid=np.load(root/'has_valid_map.npy',mmap_mode='r')
    margin,uncovered=[],[]
    for j in range(0,len(ids),64):
        batch=x[j:j+64]
        ix=ids[j:j+64]
        labels=dict(sdf=torch.from_numpy(grid[ix]),has_valid_map=torch.from_numpy(valid[ix]))
        points,_=body_circles(batch[...,:2],GEOMETRY,batch[...,2])
        dist,mask=road_distance(points,labels)
        margin.append(dist.masked_fill(~mask,torch.inf).flatten(2).amin(2).numpy())
        uncovered.append((~mask).sum((2,3)).numpy())
    margin,uncovered=map(np.concatenate,(margin,uncovered))
    flip=(margin>=0)!=stored
    max_abs=float(np.max(np.abs(margin[flip]),initial=0))
    assert max_abs<1e-4 and not torch.cuda.is_initialized()
    out=a.val/'road_replay.npz'
    np.savez(out,tokens=tokens,uncovered=uncovered,margin=margin,flip=flip)
    summary=dict(frames=len(ids),flips=int(flip.sum()),max_abs_flip_m=max_abs,
                 all_points_masked=int((uncovered==32).sum()),any_masked=int((uncovered>0).sum()),
                 candidates=stored.size,source_sha256=digest(__file__),file_sha256=digest(out))
    atomic_json(a.val/'road_replay.json',summary)
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','val'):
        p.add_argument('--'+k,required=True,type=Path)
    main(p.parse_args())
