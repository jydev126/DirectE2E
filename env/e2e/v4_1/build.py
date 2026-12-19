"""Build immutable, row-aligned NAVSIM full-future and 200 m road shards on CPU."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import pickle
import time

import numpy as np

from env.navsim import build_road_sdf_v4 as road
from . import geometry as geo
from env.navsim.build_road_sdf_v4 import atomic, read, save, sha, SIZE

ROOT = Path(geo.CACHE)
SHARDS = ROOT / 'shards'


def load_rows(indices):
    logs = defaultdict(dict)
    for i in indices:
        row = ROWS[i]
        logs[row['log']][row['token']] = i
    for log, tokens in logs.items():
        assert Path(log).name == log
        with (Path(os.environ['OPENSCENE_DATA_ROOT']) / 'navsim_logs/trainval' / (log+'.pkl')).open('rb') as f:
            frames = pickle.load(f)
        for j, frame in enumerate(frames):
            if frame['token'] in tokens:
                yield tokens.pop(frame['token']), frames[j:j+9]
        assert not tokens


def inspect(k):
    stem = SHARDS / f'{k:04d}'
    meta = read(stem.with_suffix('.json'))
    n = min(SIZE, len(ROWS)-k*SIZE)
    assert meta['binding'] == BINDING and meta['start'] == k*SIZE and meta['frames'] == n
    counts = np.array(meta['counts'])
    assert counts.shape == (n, 8) and (counts >= 0).all()
    for suffix, key, shape, dtype in (('.npy', 'sha256', (n, *geo.SHAPE), np.float16),
                                      ('.boxes.npy', 'boxes', (counts.sum(), 5), np.float32)):
        path = stem.with_suffix(suffix)
        assert sha(path) == meta[key]
        arr = np.load(path, mmap_mode='r')
        assert arr.shape == shape and arr.dtype == dtype and np.isfinite(arr).all()
        if key == 'boxes':
            assert (arr[:, 2:4] > 0).all()
        else:
            assert (arr > 0).any((1, 2)).all()
    return dict(metadata=sha(stem.with_suffix('.json')), sha256=meta['sha256'], boxes=meta['boxes'],
                max_boxes=int(counts.max()), total=int(counts.sum()), over32=int((counts > 32).sum()),
                more=int((counts > OLD_VALID[k*SIZE:k*SIZE+n].sum(1)).any(1).sum()))


def build(k):
    stem = SHARDS / f'{k:04d}'
    if stem.with_suffix('.json').exists():
        return inspect(k)
    start = k * SIZE
    n = min(SIZE, len(ROWS)-start)
    grids = np.empty((n, *geo.SHAPE), np.float16)
    future = [None] * n
    for i, window in load_rows(range(start, start+n)):
        r = i-start
        pose = road.Scene._build_ego_status(window[0]).ego_pose
        grids[r], ok = geo.raster(window[0]['map_location'], pose)
        assert ok and future[r] is None, i
        future[r] = geo.future_boxes(window)
    counts = np.array([[len(step) for step in row] for row in future])
    assert (counts >= OLD_VALID[start:start+n].sum(1)).all()
    boxes = np.concatenate([step for row in future for step in row])
    p, q = stem.with_suffix('.npy'), stem.with_suffix('.boxes.npy')
    atomic(p, lambda f: np.save(f, grids))
    atomic(q, lambda f: np.save(f, boxes))
    save(stem.with_suffix('.json'), dict(binding=BINDING, start=start, frames=n, sha256=sha(p),
         boxes=sha(q), counts=counts.tolist(), valid=[True]*n))
    return inspect(k)


def smoke():
    # Include different headings and compare original valid objects independent of slot order.
    samples = np.linspace(0, len(ROWS)-1, 32, dtype=int)
    extra = 0
    for i, window in load_rows(samples):
        pose = road.Scene._build_ego_status(window[0]).ego_pose
        grid, valid = geo.raster(window[0]['map_location'], pose)
        assert valid and grid.shape == geo.SHAPE and np.isfinite(grid).all()
        steps = geo.future_boxes(window)
        for t, step in enumerate(steps):
            raw = np.asarray(window[t+1]['anns']['gt_boxes']).reshape(-1, 7)
            assert len(step) == (np.isfinite(raw).all(1) & (raw[:, 3:6] > 0).all(1)).sum()
            old = OLD_BOXES[i, OLD_VALID[i, :, t], t]
            extra += len(step) - len(old)
            for box in old:
                assert (np.abs(step-box).max(1) < 1e-4).any(), (i, t, box)
    assert extra > 0
    return dict(frames=len(samples), extra=int(extra), binding=BINDING)


def main(args):
    global ROWS, BINDING, OLD_VALID, OLD_BOXES
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and 1 <= args.workers <= 96
    road.cv2.setNumThreads(1)
    start = time.monotonic()
    from .migration import SOURCE as cfg
    cache = Path(cfg['cache'])
    base = read(cache/'identity.json')
    source = read(Path(cfg['road_cache'])/'identity.json')
    assert source['row_identity'] == sha(cache/'identity.json')
    assert source['layers'] == [layer.name for layer in road.LAYERS] and source['resolution'] == geo.RESOLUTION
    OLD_VALID = np.load(cache/'future_valid.npy', mmap_mode='r')
    OLD_BOXES = np.load(cache/'future_boxes.npy', mmap_mode='r')
    ROWS = [None] * len(base['tokens'])
    for split in ('train', 'val'):
        assert sha(Path(cfg['manifests'])/(split+'_manifest.json')) == source['manifests'][split]
        indices = np.flatnonzero(np.array(base['splits']) == split)
        for i, row in zip(indices, road.manifest(cfg['manifests'], split), strict=True):
            assert row['token'] == base['tokens'][i]
            ROWS[i] = row
    assert all(ROWS) and len(ROWS) == 103288
    for p, digest in source['map_sha256'].items():
        assert sha(p) == digest
        city = Path(p).parents[1].name
        api = road.Scene._build_map_api(city)
        polys = np.concatenate([api._get_vector_map_layer(l).geometry.to_numpy() for l in road.LAYERS])
        road.MAPS[city] = (polys, road.sh.STRtree(polys))
    assert len(road.MAPS) == 4
    identity = dict(source, shape=list(geo.SHAPE), extent=list(geo.EXTENT), source=sha(__file__),
                    geometry=sha(geo.__file__), road_source=sha(road.__file__), future='all_per_step',
                    frozen={n:sha(cache/(n+'.npy')) for n in ('pseudo', 'pseudo_valid', 'sample_weight')})
    path = ROOT/'identity.json'
    if path.exists():
        assert read(path) == identity
    else:
        save(path, identity)
    BINDING = sha(path)
    demo = smoke()
    print('smoke', demo, flush=True)
    save(ROOT/'smoke.json', demo)
    if args.smoke_only:
        return
    n = (len(ROWS)+SIZE-1)//SIZE
    result = [None]*n
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        pending = {pool.submit(build, k): k for k in range(n)}
        for count, job in enumerate(as_completed(pending), 1):
            result[pending[job]] = job.result()
            if count % 16 == 0 or count == n:
                print('verified', count, n, round(time.monotonic()-start, 1), flush=True)
    summary = dict(valid=len(ROWS), max_boxes=max(r['max_boxes'] for r in result),
                   **{k:sum(r[k] for r in result) for k in ('total', 'more', 'over32')})
    assert all(sha(cache/(k+'.npy')) == v for k, v in identity['frozen'].items())
    save(ROOT/'manifest.json', dict(passed=True, complete=True, binding=BINDING, frames=len(ROWS),
         stats=dict(all=summary), shards=result, seconds=time.monotonic()-start, workers=args.workers))
    print('verified all', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--smoke-only', action='store_true')
    main(parser.parse_args())
