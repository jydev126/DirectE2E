"""Join a validation log to its NAVSIM annotations, nuPlan map and eight cameras."""
import argparse
import base64
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import pickle
import re

import numpy as np

from env.e2e.listwise_cache import read
from env.evaluation.navsim_contract import CAMERAS, load_validation, quality_names
from env.runtime import atomic_json, digest


def map_layers(location, positions, radius=61):
    """Read only the area visible in this log, in the map's own projected CRS."""
    import pyogrio
    from pyproj import Transformer
    from shapely.geometry import MultiPoint

    root = Path(os.environ['NUPLAN_MAPS_ROOT'])
    version = read(root / (os.environ['NUPLAN_MAP_VERSION'] + '.json'))[location]['version']
    path = root / location / version / 'map.gpkg'
    meta = pyogrio.read_dataframe(path, layer='meta', IMMUTABLE='YES')
    projection = meta.loc[meta['key'] == 'projectedCoordSystem', 'value'].iloc[0]
    # Filtered validation frames can have long gaps. Do not join them with a road.
    origin = positions[0]
    patch = MultiPoint(positions).buffer(radius, resolution=6)
    bbox = Transformer.from_crs(projection, 4326, always_xy=True).transform_bounds(*patch.bounds)
    layers = {k: [] for k in ('drivable_area', 'lane', 'walkway', 'ped_crossing',
                               'lane_divider', 'road_divider', 'direction')}

    def coords(line):
        return (np.asarray(line.coords)[:, :2] - origin).round(3).tolist()

    # nuPlan's DRIVABLE_AREA includes these four polygon layers.
    sources = dict(drivable_area=['road_segments', 'intersections', 'generic_drivable_areas', 'carpark_areas'],
                   lane=['lanes_polygons'], walkway=['walkways'], ped_crossing=['crosswalks'],
                   lane_divider=['boundaries'], direction=['baseline_paths'])
    for dest, names in sources.items():
        for name in names:
            table = pyogrio.read_dataframe(path, layer=name, bbox=bbox, columns=[], IMMUTABLE='YES').to_crs(projection)
            for geom in table.geometry:
                if geom is None or geom.is_empty or not geom.intersects(patch):
                    continue
                if not geom.is_valid:
                    geom = geom.buffer(0)
                clipped = geom.intersection(patch)
                for part in getattr(clipped, 'geoms', [clipped]):
                    if part.is_empty:
                        continue
                    if dest == 'direction' and part.geom_type == 'LineString':
                        for distance in np.arange(3., part.length, 10.):
                            a = part.interpolate(distance)
                            b = part.interpolate(distance - .5)
                            layers[dest].append([round(a.x-origin[0], 3), round(a.y-origin[1], 3),
                                                 round(float(np.arctan2(a.y-b.y, a.x-b.x)), 5)])
                    elif dest == 'lane_divider' and part.geom_type == 'LineString':
                        layers[dest].append(coords(part))
                    elif part.geom_type == 'Polygon':
                        layers[dest].append([coords(part.exterior), *[coords(hole) for hole in part.interiors]])
    return layers


def actors(annotations):
    result = []
    for box, name, vel, token, track in zip(*(annotations[k] for k in (
            'gt_boxes', 'gt_names', 'gt_velocity_3d', 'instance_tokens', 'track_tokens')), strict=True):
        x, y, _, length, width, _, yaw = map(float, box)
        if min(length, width) <= 0 or not np.isfinite(box).all():
            continue
        velocity = [float(v) for v in vel[:2]] if np.isfinite(vel[:2]).all() else None
        result.append(dict(token=str(token), instance=str(track), category=str(name), xy=[x, y],
                           size=[width, length], yaw=yaw, vel=velocity))
    return result


def cameras(frame, log):
    records = []
    for camera in CAMERAS:
        name = frame['cams'][camera]['data_path']
        if not re.fullmatch(re.escape(f'{log}/{camera}/') + r'[0-9a-f]+\.jpg', name):
            raise ValueError(f'NAVSIM 相机路径异常 {name}')
        records.append(dict(camera=camera, token=Path(name).stem, path=name))
    return records


def scene_data(job, scene):
    from pyquaternion import Quaternion
    meta = read(job / 'job.json')
    identity = read(next(job.glob('identity-*.json')))
    if (identity['dataset'] != 'NAVSIM' or meta['dataset'] != 'NAVSIM'
            or meta.get('scope') not in (None, scene)
            or any(identity[k] != meta[k] for k in ('model', 'weight_key', 'checkpoint', 'manifest_sha256'))
            or meta.get('checkpoint_sha256', identity['checkpoint_sha256']) != identity['checkpoint_sha256']):
        raise ValueError('回放与任务身份不一致')
    data, logs = load_validation(identity['manifest'], identity['manifest_sha256'])
    records = logs[scene]
    log = records[0]['log']
    rows = read(job / 'predictions' / f'{scene}.json')
    root = Path(data['identity']['data_root'])
    raw_path = root / 'navsim_logs/trainval' / (log + '.pkl')
    tokens = {r['token'] for r in records}
    with raw_path.open('rb') as source:
        raw = [f for f in pickle.load(source) if f['token'] in tokens]
    location = raw[0]['map_location']
    cache = Path(identity['navsim_cache'])
    for name in ('release.json', 'rows.json', 'targets.npy', 'pseudo.npy', 'pseudo_valid.npy'):
        if digest(cache / name) != identity['input_sha256'][str(cache / name)]:
            raise ValueError(f'NAVSIM 回放标注改变 {name}')
    release = read(cache / 'release.json')
    labels = read(cache / 'rows.json')
    if release['version'] != '4.1' or any(
            release['files'][name] != identity['input_sha256'][str(cache/name)]
            for name in ('rows.json', 'pseudo.npy', 'pseudo_valid.npy', 'targets.npy')):
        raise ValueError('NAVSIM 回放 GT 版本或内容不匹配')
    if release['files']['navtrain.sqlite'] != identity['input_sha256'][data['identity']['index']]:
        raise ValueError('NAVSIM 回放缓存与验证索引不匹配')
    indices = [i for i, split in enumerate(labels['splits']) if split == 'val']
    targets, pseudo, valid = (np.load(cache / name, mmap_mode='r')
                              for name in ('targets.npy', 'pseudo.npy', 'pseudo_valid.npy'))
    positions = np.asarray([frame['ego2global_translation'][:2] for frame in raw])
    frames, images = [], []
    for row, rec, frame, position in zip(rows, records, raw, positions, strict=True):
        i = rec['index']
        j = indices[i]
        if (row['index'] != i or row['scene'] != scene or row['log'] != log or frame['log_name'] != log
                or frame['map_location'] != location or not row['token'] == rec['token'] == frame['token'] == labels['tokens'][j]
                or frames and frames[-1]['timestamp'] >= frame['timestamp']):
            raise ValueError(f'NAVSIM 回放帧错位 {i}')
        np.testing.assert_array_equal(row['gt'], targets[j, :, :2])
        np.testing.assert_array_equal(row['gt_yaws'], targets[j, :, 2])
        selected = row['conditions']['normal']
        if selected != row['proposals'][row['selected_index']]:
            raise ValueError(f'选轨与候选不匹配 {i}')
        cams = cameras(frame, log)
        items = actors(frame['anns'])
        counts = Counter(a['category'] for a in items if -16 <= a['xy'][0] <= 48 and abs(a['xy'][1]) <= 32)
        yaw = Quaternion(*frame['ego2global_rotation']).yaw_pitch_roll[0]
        frames.append(dict(index=i, token=row['token'], timestamp=int(frame['timestamp']), cameras=cams,
                           pos=(position-positions[0]).tolist(), yaw=float(yaw), actors=items, counts=counts,
                           gt=row['gt'], gtYaws=row['gt_yaws'], pseudo=pseudo[j][valid[j]].tolist(),
                           proposals=row['proposals'], proposalYaws=row['proposal_yaws'], selected=selected,
                           selectedIndex=row['selected_index'], qualityProbs=row['quality_probs'],
                           egoStatus=list(map(float, frame['ego_dynamic_state'])),
                           command=list(map(float, frame['driving_command']))))
        images.append(['/photo/navsim/' + r['path'] for r in cams])
    length, width, _, center = labels['geometry']
    return dict(dataset='NAVSIM', scene=scene, log=log, location=location, origin=positions[0].tolist(),
                description=log, model=meta['model'], weight=meta['weight'], weightKey=meta['weight_key'],
                checkpoint=identity['checkpoint_sha256'], generator=identity.get('generator_sha256'),
                qualityNames=quality_names(meta['model']), layers=map_layers(location, positions),
                ego=dict(center=[center, 0], length=length, width=width, yaw=0, origin=[0, 0]),
                images=images, frames=frames), root


def export_html(job, data, root, out):
    from env.evaluation.val_replay_server import photo
    scene = data['scene']
    with gzip.open(job / 'attribution' / f'{scene}.json.gz', 'rt') as source:
        heat = json.load(source)
    if (heat['scene'] != scene or heat['checkpoint'] != data['checkpoint'] or heat['model'] != data['model']
            or heat['weight_key'] != data['weightKey'] or heat.get('generator_sha256') != data['generator']
            or any((a['index'], a['token'], a['selectedIndex']) != (b['index'], b['token'], b['selectedIndex'])
                   for a, b in zip(heat['frames'], data['frames'], strict=True))):
        raise ValueError('归因与回放场景不一致')
    data['attribution'] = heat
    for row, frame in zip(data['images'], data['frames'], strict=True):
        for i, camera in enumerate(frame['cameras']):
            jpg = photo(camera['path'], root / 'sensor_blobs/trainval')
            row[i] = 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode('ascii')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('scene_replay.html').read_text()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace('<!--REPLAY_DATA-->', payload))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--html', type=Path, help='Export an offline replay with all eight cameras and both gradients')
    args = p.parse_args()
    view, root = scene_data(args.job, args.scene)
    if args.html:
        export_html(args.job, view, root, args.html)
    else:
        atomic_json(args.job / 'views' / (args.scene + '.json'), view)
