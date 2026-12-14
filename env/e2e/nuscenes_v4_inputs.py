"""Bind nuScenes records to frame-aligned CAN states and V4 navigation codes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(data, cache, split, out):
    from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
    source = data / f'bev-next-nuscenes_infos_{split}.pkl'
    infos = IndexedSerializedInfos(source)
    tokens = json.loads((cache/split/'tokens.json').read_text())
    assert tokens == infos.tokens.tolist() and len(set(tokens)) == len(infos)
    n, scenes, full = {'val': (6019, 150, 5119), 'train': (28130, 700, 23930)}[split]
    assert len(infos) == n and sum(infos.starts) == scenes
    a = dict(token=infos.tokens, scene=np.empty(n, 'U32'), ego=np.zeros((n, 4), np.float32),
             command=np.zeros((n, 4), np.float32), age_us=np.full(n, -1000000, np.int64),
             offset=np.zeros((n, 2), np.float32), valid=np.zeros((n, 6), bool),
             target=np.zeros((n, 6, 2), np.float32))
    hashes = {}
    prev = None
    for i in range(n):
        r = infos[i]
        scene, stamp = r['scene_name'], r['timestamp']
        if infos.starts[i]:
            prev = None
            assert scene not in hashes
            path = data / 'can_bus' / (scene + '_pose.json')
            payload = path.read_bytes() if path.exists() else b''
            hashes[scene] = hashlib.sha256(payload).hexdigest() if payload else None
            messages = json.loads(payload) if payload else []
            times = np.asarray([m['utime'] for m in messages], np.int64)
            assert (np.diff(times) >= 0).all()
        else:
            assert scene == a['scene'][i-1] and r['prev'] == tokens[i-1]
        j = int(np.searchsorted(times, stamp, side='right')) - 1
        # Missing CAN uses only previous/current odometry. No next-frame velocity at scene start.
        pos = np.asarray(r['ego2global_translation'])
        rot = Quaternion(r['ego2global_rotation']).rotation_matrix
        if j >= 0 and 0 <= stamp - times[j] <= 100000:
            msg = messages[j]
            a['ego'][i] = [*msg['vel'][:2], *msg['accel'][:2]]
            a['age_us'][i] = stamp - times[j]
        elif prev is None and len(times) and 0 < times[0] - stamp <= 50000:
            # At scene start the recording often starts a few ms after the LiDAR timestamp.
            # Use only the CAN measurement already attached to this same nuScenes keyframe.
            msg = messages[0]
            a['ego'][i] = [*msg['vel'][:2], *msg['accel'][:2]]
            np.testing.assert_allclose(a['ego'][i], np.asarray(r['can_bus'])[[13,14,7,8]], atol=1e-5)
            a['age_us'][i] = stamp - times[0]
        elif prev is not None:
            dt = (stamp - prev[0]) * 1.e-6
            assert dt > 0
            a['ego'][i, 0] = (rot.T @ (pos - prev[1]))[0] / dt
        prev = stamp, pos
        a['scene'][i] = scene
        a['offset'][i] = r['lidar2ego_translation'][:2]
        # nuScenes [positive y, negative y, straight] -> NAVSIM [left, straight, right, other].
        cmd = r['gt_ego_fut_cmd']
        assert cmd.sum() == 1 and cmd.max() == 1
        a['command'][i, :3] = cmd[[0, 2, 1]]
        a['target'][i] = np.cumsum(r['gt_ego_fut_trajs'][:6], 0)
        a['valid'][i] = r['gt_ego_fut_masks'][:6]
    assert np.isfinite(a['ego']).all() and np.isfinite(a['target']).all()
    assert len(set(a['scene'])) == scenes and a['valid'].all(1).sum() == full
    assert (a['valid'] == np.minimum.accumulate(a['valid'], 1)).all()
    dest = out / (split + '.npz')
    out.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as f:
        np.savez(f, **a)
    info = dict(split=split, frames=n, scenes=scenes, full=full, sha256=digest(dest),
                records_sha256=digest(infos.path), index_sha256=digest(source.with_suffix('.record_index.npz')),
                inputs_sha256=digest(__file__), fallback=int((a['age_us'] == -1000000).sum()),
                first_frame_can=int(((a['age_us'] < 0) & (a['age_us'] >= -50000)).sum()),
                max_first_frame_lag_us=int(-a['age_us'][a['age_us'] >= -50000].min()),
                max_age_us=int(a['age_us'].max()), state_percentiles=np.percentile(a['ego'], [0,50,100], axis=0).tolist(),
                commands=a['command'].sum(0).tolist(), can_sources=hashes)
    dest.with_suffix('.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print({k:v for k,v in info.items() if k != 'can_sources'}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['val','train'], required=True)
    a = p.parse_args()
    prepare(a.data, a.cache, a.split, a.out)
