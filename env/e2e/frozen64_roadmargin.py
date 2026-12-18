"""Attach first outside corner distances to the audited v1.1 events, without simulating again."""
import gc
import lzma
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import pandas as pd
import shapely as sh
from navsim.common.dataloader import MetricCacheLoader

from env.e2e.frozen64_road import geom, OUT, WORK, np, read, eq, digest

STAGES = ['knot', 'open', 'tracked']


def measure(i):
    idx = groups[i]
    token = tokens[idx[0]]
    path, expected = files[i]
    assert digest(path) == expected
    cache = pickle.loads(lzma.decompress(Path(path).read_bytes()))
    assert cache.file_path.parent.name == token
    area = cache.drivable_area_map
    polygons = [area._geometries[j] for j in area.get_indices_of_map_type(geom.LAYERS)]
    tree = sh.STRtree(polygons)
    pts = coords[idx].reshape(-1, 2)
    valid = np.isfinite(pts).all(axis=1)
    points = sh.points(pts[valid])
    nearest = tree.nearest(points)
    distance = sh.distance(points, tree.geometries[nearest])
    assert np.isfinite(distance).all()
    margins = np.full(len(pts), np.nan)
    margins[valid] = -distance
    return idx, margins.reshape(len(idx), -1)


def audit(split):
    global groups, coords, files, tokens
    df = pd.read_csv(OUT/f'events_{split}.csv', dtype={'token': str}, float_precision='round_trip')
    stages = STAGES.copy()
    if split == 'val':
        shape = pd.read_csv(OUT/'val_shape.csv', float_precision='round_trip')
        df = df.merge(shape, on=['frame', 'candidate_idx'], how='left', validate='1:1')
        stages.append('corner20')
        cfg = read('configs/e2e/navsim_v4_kinematic.json')
        paths = {r['token']: (r['path'], r['sha256']) for r in read(cfg['metric_index'])['records']
                 if r['split'] == 'val'}
    else:
        paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
        hashes = [h for j in range(400) for h in read(WORK/'geometry_navtest'/f'{j:04d}.json')['cache']]
    coords = df[[s+'_'+d for s in stages for d in 'xy']].to_numpy().reshape(len(df), len(stages), 2)
    tokens = df.token.to_numpy()
    bad = np.isfinite(coords[:, :, 0])
    eq(bad, np.isfinite(coords[:, :, 1]))
    eq(bad, (df[stages] == False).to_numpy())
    groups = {i: a for i, a in df.groupby('frame').indices.items() if bad[a].any()}
    files = {}
    for i, ids in groups.items():
        token = tokens[ids[0]]
        files[i] = paths[token] if split == 'val' else (paths[token], hashes[i])
    out = np.full(bad.shape, np.nan)
    print(split, 'frames', len(groups), 'events', bad.sum())
    measure(next(iter(groups)))
    gc.collect()
    gc.freeze()
    with mp.get_context('fork').Pool(10) as pool:
        for j, (idx, margins) in enumerate(pool.imap_unordered(measure, groups, chunksize=8)):
            out[idx] = margins
            if j % 2000 == 0:
                print(split, j)
    eq(np.isfinite(out), bad)
    result = df[['run_id','split','protocol','frame','token','log_name','time_us','candidate_idx','selected']].copy()
    for j, name in enumerate(stages):
        result[name+'_first_margin'] = out[:, j]
    result.to_csv(OUT/f'margins_{split}.csv', index=False)
    for run, frame in result[result.selected].groupby('run_id'):
        print(run, split, frame.tracked_first_margin.describe().to_dict())


if __name__ == '__main__':
    geom.no_device()
    for name in sys.argv[1:] or ['navtest', 'val']:
        assert name in {'navtest','val'}
        audit(name)
    geom.no_device()
