"""Reconstruct the exact SQLite windows from each source log. No model labels here."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import pickle
import random
import sqlite3
import zlib

import numpy as np
from pyquaternion import Quaternion

from env.e2e import build_v5d_cache as cache
from env.e2e.v3_data import manifest
from env.navsim.data import StateSE2, convert_absolute_to_relative_se2_array
from .common import WORK, SPLITS, base, config, gate_indices, read, save, sha


def time_axis(times):
    if times is None:
        return [1.5, 1., .5]
    if len(times) != 4 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError(f'Invalid timestamp sequence {times}')
    return [(times[-1]-t)/1e6 for t in times[:-1]]


def relative(frames):
    absolute = np.array([[*f['ego2global_translation'][:2],
                          Quaternion(*f['ego2global_rotation']).yaw_pitch_roll[0]] for f in frames], 'd')
    return convert_absolute_to_relative_se2_array(StateSE2(*absolute[-1]), absolute).tolist()


def by_log(job):
    split, log, expected, uri, wanted = job
    raw = (Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(log+'.pkl')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Source log drift {log}')
    frames = pickle.loads(raw)
    result = []
    db = sqlite3.connect(uri, uri=True)
    for j, frame in enumerate(frames):
        token = frame['token']
        if token not in wanted:
            continue
        window = frames[j-3:j+1]
        blob, = db.execute('SELECT data FROM scenes WHERE split=? AND token=?', (split, token)).fetchone()
        history, _ = pickle.loads(zlib.decompress(blob))
        if len(window) != 4 or len(set(f['token'] for f in window)) != 4:
            raise ValueError(f'Incomplete {log}/{token}')
        for h, f in zip(history, window, strict=True):
            cache.old.check_raw(f)
            if f['log_name'] != log or any(not np.array_equal(h[k], f[k]) for k in
                                          ('ego2global_translation', 'ego2global_rotation')):
                raise ValueError(f'Pose mismatch {log}/{token}/{f["token"]}')
            for cam in cache.old.CAMERAS:
                for k in ('data_path', 'cam_intrinsic', 'distortion', 'sensor2lidar_rotation', 'sensor2lidar_translation'):
                    if not np.array_equal(h['cams'][cam][k], f['cams'][cam][k]):
                        raise ValueError((log, token, f['token'], cam, k))
        times = [int(f['timestamp']) for f in window]
        result.append(dict(index=wanted[token], token=token, log=log, keys=[f['token'] for f in window],
                           timestamps=times, age=time_axis(times), poses=relative(window)))
    db.close()
    if len(result) != len(wanted):
        raise ValueError(f'Incomplete join in {log}')
    return result


def old_rows(split):
    path = base.CACHE/f'full_{split}.json'
    data = read(path)
    release = read(base.WORK/'train/release.json')
    if (sha(path) != release[str(path)] or data['binding'] != sha(base.CACHE/'identity.json')
            or data['binding'] != release[str(base.CACHE/'identity.json')]):
        raise ValueError('Original feature manifest drift')
    return data['records']


def main():
    cfg = config()
    previous = read(base.CACHE/'identity.json')
    if any(previous[k] != v for k, v in cache.old.data_identity(cfg).items()):
        raise ValueError('Index or split changed')
    audit = cache.old.WORK/'raw_audit.json'
    if sha(audit) != previous['raw_audit']:
        raise ValueError('Source audit digest')
    raw = read(audit)['raw']
    uri = Path(cfg['index']).resolve().as_uri()+'?mode=ro&immutable=1'
    summary, seen = {}, set()
    with ProcessPoolExecutor(16) as pool:
        for split, n in SPLITS.items():
            rows = manifest(cfg['manifests'], split)
            known = old_rows(split)
            groups = defaultdict(dict)
            for i, (row, old) in enumerate(zip(rows, known, strict=True)):
                if (i, row['token']) != (old['index'], old['token']):
                    raise ValueError(row)
                groups[row['log']][row['token']] = i
            jobs = [(split, log, raw[log], uri, wanted) for log, wanted in groups.items()]
            windows = sorted((r for part in pool.map(by_log, jobs) for r in part), key=lambda r: r['index'])
            if [r['index'] for r in windows] != list(range(n)):
                raise ValueError('Window coverage')
            hist, owner = set(), {}
            for r in windows:
                for t in r['keys']:
                    if owner.setdefault(t, r['log']) != r['log'] or t in seen:
                        raise ValueError(f'Ambiguous frame {t}')
                hist.update(r['keys'][:3])
            seen.update(owner)
            missing = hist - {r['token'] for r in known}
            if split == 'train':
                rng = random.Random(0)
                logs = sorted(groups)
                rng.shuffle(logs)
                ids = [rng.choice(list(groups[log].values())) for log in logs[:500]]
                save(WORK/'diagnostic.json', [windows[i] for i in ids])
            save(WORK/f'{split}.json', windows)
            summary[split] = dict(windows=n, logs=len(groups), unique_history=len(hist), missing=len(missing),
                                  reuse=1-len(missing)/len(hist), additional_bytes=len(missing)*known[0]['bytes'],
                                  index=sha(WORK/f'{split}.json'), original=sha(base.CACHE/f'full_{split}.json'))
            print(split, summary[split])
    save(WORK/'windows.json', dict(splits=summary, source=sha(__file__), old=sha(base.CACHE/'identity.json'),
                                   diagnostic=sha(WORK/'diagnostic.json')))


if __name__ == '__main__':
    main()
