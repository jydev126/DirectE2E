"""Build independent, row-aligned V4.1 road and all per-step future labels."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import pickle
import zipfile

import cv2
import numpy as np
import shapely
import yaml
from env.navsim import build_road_sdf_v4 as road, data

from env.e2e.v4_1 import geometry as geo

ROOT = Path('data/simscale')
CACHE = Path('work_dirs/simscale/v4.1/cache')
CHECK = Path('work_dirs/simscale_check')


@lru_cache(None)
def train_logs():
    _, split = data.split_config()
    cfg = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config'
    test = yaml.safe_load((cfg / 'common/train_test_split/scene_filter/navtest.yaml').read_text())
    groups = yaml.safe_load((cfg / 'training/default_train_val_test_log_split.yaml').read_text())
    excluded = set(test['log_names']) | set(groups['val_logs']) | set(groups.get('test_logs', []))
    return {k for k, value in split.items() if value == 'train'} - excluded


def frames(archive, row):
    log, key = row['source_log'], row['id']
    if log not in train_logs():
        raise ValueError(f'Not a train log: {log}')
    name = f'{log}-{key}'
    seq = pickle.loads(archive.read(f'meta_datas/{name}.pkl'))
    if (len(seq) != 12 or seq[3]['token'] != row['token']
            or any(f['log_name'] != name or f['scene_token'] != key for f in seq)
            or not np.all(np.diff([f['timestamp'] for f in seq]) == 500000)):
        raise ValueError(f'Invalid frame join or cadence: {name}')
    return seq


def target(seq):
    poses = np.array([data.Scene._build_ego_status(f).ego_pose for f in seq[3:]])
    return data.convert_absolute_to_relative_se2_array(data.StateSE2(*poses[0]), poses[1:])


def build(name):
    if os.environ.get('CUDA_VISIBLE_DEVICES') or Path(name).name != name:
        raise ValueError('Require CPU and a shard basename')
    cv2.setNumThreads(1)
    manifest = ROOT / 'manifests' / (name + '.json')
    meta = road.read(manifest)
    rows = meta['records']
    path = ROOT / 'shards' / (name + '.zip')
    if road.sha(path) != meta['sha256'] or len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Shard hash or uniqueness check failed')
    n = len(rows)
    labels = dict(sdf=np.empty((n, *geo.SHAPE), np.float16))
    futures = []
    maps = {}
    with zipfile.ZipFile(path) as archive:
        for i, row in enumerate(rows):
            seq = frames(archive, row)
            np.testing.assert_allclose(target(seq), row['target'], atol=1e-6)
            f = seq[3]
            city = f['map_location']
            if city not in road.MAPS:
                api = data.Scene._build_map_api(city)
                polys = np.concatenate([api._get_vector_map_layer(k).geometry.to_numpy() for k in road.LAYERS])
                road.MAPS[city] = polys, shapely.STRtree(polys)
                print(city, len(polys))
            maps[city] = len(road.MAPS[city][0])
            pose = data.Scene._build_ego_status(f).ego_pose
            labels['sdf'][i], valid = road.raster(city, pose)
            if not valid:
                raise ValueError(f'No road coverage at {row["id"]}')
            futures.append(geo.future_boxes(seq[3:]))
    slots = max(1,max(len(step) for steps in futures for step in steps))
    boxes, valid = zip(*(geo.padded(steps,slots) for steps in futures))
    labels.update(future_boxes=np.stack(boxes),future_valid=np.stack(valid))
    if not all(np.isfinite(v).all() for v in labels.values()):
        raise ValueError('Nonfinite labels')
    count = int(labels['future_valid'].sum())
    assert count == sum(len(step) for steps in futures for step in steps)
    out = CACHE / name
    hashes = {}
    for key, a in labels.items():
        dest = out / (key + '.npy')
        road.atomic(dest, lambda stream: np.save(stream, a))
        np.testing.assert_array_equal(a, np.load(dest, mmap_mode='r'))
        hashes[key] = road.sha(dest)
    report = dict(frames=n, future_valid=count, maps=maps, layers=[k.name for k in road.LAYERS],
                  extent=list(geo.EXTENT), resolution=geo.RESOLUTION, future="all_per_step", max_boxes=slots, sha256=hashes,
                  manifest_sha256=road.sha(manifest), shard_sha256=meta['sha256'],
                  sources={p: road.sha(p) for p in [__file__, road.__file__, geo.__file__]})
    road.save(out / 'identity.json', report)
    print(name, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    for shard in parser.parse_args().names:
        build(shard)
