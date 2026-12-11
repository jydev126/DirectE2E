"""Export one scene of the saved nuScenes MMP inference for offline replay.

Run with the project environment and scene_replay.html beside this script.
The JSON is the numeric record. The HTML embeds the six camera views.
"""
import argparse
import base64
import gzip
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from shapely.geometry import box
import torch

from env.preprocess import build_nuscenes_mmp_cache as cache
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from nuscenes.map_expansion.arcline_path_utils import discretize_lane

CAMERAS = tuple('CAM_' + s for s in (
    'FRONT_LEFT', 'FRONT', 'FRONT_RIGHT', 'BACK_LEFT', 'BACK', 'BACK_RIGHT'))
AREA = ('drivable_area', 'lane', 'walkway', 'ped_crossing')
LINES = ('lane_divider', 'road_divider')


def visible(x, y):
    return -16 <= x <= 48 and abs(y) <= 32


def pose(info):
    return (np.asarray(info['ego2global_translation']),
            Quaternion(info['ego2global_rotation']).rotation_matrix)


def choose_scene(scenes, infos, nusc):
    # Rank by traffic in the displayed viewport during a sustained turn.
    ranked = []
    for name, rows in scenes.items():
        turns = [r for r in rows if all(r['valid_mask']) and abs(r['gt'][-1][1]) >= 3]
        if len(turns) < 8:
            continue
        counts = []
        for r in turns:
            info = infos[r['index']]
            assert info['token'] == r['token']
            pos, rot = pose(info)
            anns = (nusc.get('sample_annotation', t) for t in nusc.get('sample', r['token'])['anns'])
            counts.append(sum(visible(*((np.asarray(a['translation']) - pos) @ rot)[:2])
                              for a in anns if a['category_name'].startswith(('human.', 'vehicle.'))))
        ranked.append((float(np.median(counts)), len(turns), name))
    return max(ranked)[2]


def extract_map(map_api, infos):
    positions = np.array([i['ego2global_translation'][:2] for i in infos])
    # Superset of every rotated 64 x 64 m viewport.
    bounds = (*positions.min(0) - 60, *positions.max(0) + 60)
    patch = box(*bounds)
    origin = positions[0]
    def coords(seq):
        return (np.asarray(seq)[:, :2] - origin).round(3).tolist()
    layers = {k: [] for k in (*AREA, *LINES, 'direction')}
    records = map_api.get_records_in_patch(bounds, list(AREA + LINES), mode='intersect')
    for key in AREA:
        for token in records[key]:
            rec = map_api.get(key, token)
            for p in rec['polygon_tokens'] if key == 'drivable_area' else [rec['polygon_token']]:
                geom = map_api.extract_polygon(p).intersection(patch)
                for g in getattr(geom, 'geoms', [geom]):
                    if g.geom_type == 'Polygon' and not g.is_empty:
                        layers[key].append([coords(g.exterior.coords), *[coords(x.coords) for x in g.interiors]])
    for key in LINES:
        for token in records[key]:
            rec = map_api.get(key, token)
            geom = map_api.extract_line(rec['line_token']).intersection(patch)
            for g in getattr(geom, 'geoms', [geom]):
                if g.geom_type == 'LineString' and not g.is_empty:
                    layers[key].append(coords(g.coords))
    for rec in map_api.lane + map_api.lane_connector:
        arc = map_api.arcline_path_3.get(rec['token'])
        if arc:
            for x, y, yaw in discretize_lane(arc, resolution_meters=1.)[3::10]:
                if bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]:
                    layers['direction'].append([round(x-origin[0],3), round(y-origin[1],3), round(yaw,5)])
    return layers, origin


def get_actors(nusc, sample, pos, rot):
    actors = []
    for token in sample['anns']:
        a = nusc.get('sample_annotation', token)
        center = (np.asarray(a['translation']) - pos) @ rot
        yaw_vector = rot.T @ Quaternion(a['rotation']).rotation_matrix[:, 0]
        yaw = np.arctan2(yaw_vector[1], yaw_vector[0])
        vel = nusc.box_velocity(token)
        velocity = (vel @ rot)[:2].round(4).tolist() if np.isfinite(vel).all() else None
        actors.append(dict(category=a['category_name'], instance=a['instance_token'], token=token,
                           xy=center[:2].round(4).tolist(), size=a['size'][:2], yaw=round(yaw,6), vel=velocity))
    return actors


def cameras(nusc, sample, root, info, *, linked=False):
    records, photos = [], []
    for key in CAMERAS:
        sd = nusc.get('sample_data', sample['data'][key])
        assert sd['sample_token'] == sample['token'] and sd['is_key_frame']
        assert sd['token'] == info['cams'][key]['sample_data_token']
        records.append(dict(camera=key, token=sd['token'], path=sd['filename'], timestamp=sd['timestamp']))
        if linked:
            photos.append('/photo/' + sd['filename'])
            continue
        with Image.open(root/sd['filename']) as img:
            assert img.size == (sd['width'], sd['height'])
            img.thumbnail((896, 504), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            img.convert('RGB').save(buffer, 'JPEG', quality=86, optimize=True)
        photos.append('data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'))
    return records, photos


def load_context(data_root, geometry, vocab_path):
    infos = IndexedSerializedInfos(str(data_root/'bev-next-nuscenes_infos_val.pkl'))
    manifest = json.loads((geometry/'manifest.json').read_text())
    assert manifest['complete'] and manifest['frames'] == len(infos)
    torch.set_num_threads(1)
    cache.init_worker(data_root)
    obb = torch.load(geometry/'future_obbs.pt', map_location='cpu', weights_only=False)
    sdf = np.memmap(geometry/'drivable_sdf.dat', mode='r', dtype=np.float16, shape=(len(infos),288,288))
    vocab = np.load(vocab_path)
    return infos, manifest, obb, sdf, vocab


def scene_data(rows, context, data_root, *, linked=False):
    infos, manifest, obb, sdf, vocab = context
    nusc = cache.NUSC
    rows = sorted(rows, key=lambda r: infos[r['index']]['timestamp'])
    scene = rows[0]['scene']
    scene_infos = [infos[r['index']] for r in rows]
    print('Selected', scene, len(rows), flush=True)
    official = nusc.get('scene', rows[0]['scene_token'])
    assert official['nbr_samples'] == len(rows)
    maps, origin = extract_map(cache.MAPS[rows[0]['location']][0], scene_infos)
    frames, images = [], []
    expected = official['first_sample_token']
    for row, info in zip(rows, scene_infos):
        i, token = row['index'], row['token']
        assert expected == token == info['token'] == manifest['tokens'][i]
        sample = nusc.get('sample', token)
        expected = sample['next']
        gt, mask = np.array(row['gt'], np.float32), np.array(row['valid_mask'], bool)
        np.testing.assert_allclose(gt, np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6], atol=1e-5)
        np.testing.assert_array_equal(mask, info['gt_ego_fut_masks'][:6])
        proposals, selected = row['proposals'], row['conditions']['normal']
        assert not proposals or np.shape(proposals) in ((32, 6, 2), (64, 6, 2))
        sel_idx = None
        if proposals:
            if row.get('selected_index') is not None:
                sel_idx = int(row['selected_index'])
                assert 0 <= sel_idx < len(proposals) and np.allclose(proposals[sel_idx], selected, atol=1e-5)
            else:
                assert selected in proposals
                sel_idx = proposals.index(selected)
        ps, valid, _ = cache.select_pseudo(info, gt, mask, obb['boxes'][i].numpy(),
                                           obb['valid_mask'][i].numpy(), sdf[i].astype(np.float32),
                                           bool(obb['has_map'][i]), vocab)
        pos, rot = pose(info)
        actors = get_actors(nusc, sample, pos, rot)
        cams, photos = cameras(nusc, sample, data_root, info, linked=linked)
        counts = Counter(a['category'] for a in actors if visible(*a['xy']))
        frame_rec = dict(index=i, token=token, timestamp=sample['timestamp'], cameras=cams,
                         pos=(pos[:2]-origin).tolist(), yaw=float(np.arctan2(rot[1,0],rot[0,0])),
                         actors=actors, counts=counts, gt=gt[mask].tolist(), pseudo=ps[valid].tolist(),
                         proposals=proposals, selected=selected, selectedIndex=sel_idx)
        if row.get('quality_probs') is not None:
            frame_rec['qualityProbs'] = row['quality_probs']
        frames.append(frame_rec)
        images.append(photos)
    assert not expected
    return dict(scene=scene, location=rows[0]['location'], description=official['description'],
                origin=origin.tolist(), layers=maps, frames=frames), images


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('predictions', 'geometry', 'vocab', 'data-root', 'out', 'figure-dir'):
        p.add_argument('--'+arg, required=True, type=Path)
    p.add_argument('--scene', help='Otherwise choose a dense turning scene from the validation run')
    p.add_argument('--attribution', type=Path, help='Embed the matching scene attribution JSON.gz for offline viewing')
    args = p.parse_args()
    scenes = defaultdict(list)
    hashes = set()
    model, weight, weight_key = 'bev_planner_fb_mmp.py', 'Final EMA', 'state_dict'
    job = args.predictions if (args.predictions / 'predictions').is_dir() else args.predictions.parent
    if list((job / 'predictions').glob('scene-*.json')):
        identities = [json.loads(p.read_text()) for p in sorted(job.glob('identity-*.json'))]
        if not identities or any(i != identities[0] for i in identities):
            raise ValueError('回放推理身份缺失或分片不一致')
        identity = identities[0]
        hashes.add(identity['checkpoint_sha256'])
        model = identity.get('model', Path(identity['config']).name)
        weight_key = identity.get('weight_key', 'state_dict')
        weight = Path(identity['checkpoint']).name + '#' + ('raw' if weight_key == 'model' else weight_key)
        for filename in sorted((job / 'predictions').glob('scene-*.json')):
            scenes[filename.stem] = json.loads(filename.read_text())
    else:
        for filename in sorted(args.predictions.glob('rank*.jsonl')):
            hashes.add(json.loads(filename.with_suffix('.meta.json').read_text())['checkpoint_sha256'])
            for line in filename.open():
                r = json.loads(line)
                scenes[r['scene']].append(r)
    assert len(hashes) == 1
    context = load_context(args.data_root, args.geometry, args.vocab)
    scene = args.scene or choose_scene(scenes, context[0], cache.NUSC)
    data, images = scene_data(scenes[scene], context, args.data_root)
    data.update(checkpoint=hashes.pop(), model=model, weight=weight, weightKey=weight_key)
    args.out.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    (args.out/(scene+'.json')).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    data['images'] = images
    if args.attribution is None and (job / 'attribution' / (scene + '.json.gz')).is_file():
        args.attribution = job / 'attribution' / (scene + '.json.gz')
    if args.attribution:
        with gzip.open(args.attribution, 'rt', encoding='utf-8') as stream:
            heat = json.load(stream)
        def identities(record):
            return [(f['index'], f['token']) for f in record['frames']]
        if (heat['checkpoint'] != data['checkpoint'] or heat['scene'] != scene or identities(heat) != identities(data)
                or heat.get('weight_key', weight_key) != weight_key):
            raise ValueError('归因的模型权重或场景帧与回放不符')
        data['attribution'] = heat
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<','\\u003c')
    template = Path(__file__).with_name('scene_replay.html').read_text()
    (args.figure_dir/(scene+'.html')).write_text(template.replace('<!--REPLAY_DATA-->', payload))
    print(scene, len(data['frames']), 'frames', flush=True)


if __name__ == '__main__':
    main()
