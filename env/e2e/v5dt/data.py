"""Plan all reads before materializing any large feature. Unique history stays on host."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from env.e2e import build_v5d_cache as teacher
from env.e2e.v4_data import V4Dataset
from .common import CACHE, WORK, config, gate_indices, read
from .windows import old_rows


def file_path(split, row):
    if row.get('new'):
        return CACHE/split/row['token'][:2]/(row['token']+'.npz')
    return teacher.frame_path(split, row['token'])


def load(split, row):
    path = file_path(split, row)
    payload = path.read_bytes()
    if len(payload) != row['bytes'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
        raise ValueError(f'Damaged feature {path}')
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        return teacher.validate(dict(f)), len(payload)


def plan(rows):
    # A key includes the split, log and, for synthetic inputs, the branch identity.
    def key(row, t):
        return (row['scope'], row['keys'][t])
    current = [key(row, 3) for row in rows]
    order = list(dict.fromkeys(current))
    positions = {k: i for i, k in enumerate(current)}
    extra, inverse = [], []
    for row in rows:
        ids = []
        for j in range(3):
            k = key(row, j)
            if k not in positions:
                positions[k] = len(current)+len(extra)
                extra.append(k)
            ids.append(positions[k])
        inverse.append(ids)
    return current, extra, order+extra, torch.tensor(inverse)


def assemble(rows, fetch, workers=1):
    current, extra, unique, inverse = plan(rows)
    poses = np.asarray([r['poses'] for r in rows], np.float32)
    times = np.asarray([r['age'] for r in rows], np.float32)
    if (poses.shape != (len(rows), 4, 3) or not np.isfinite(poses).all()
            or not np.allclose(poses[:, -1], 0, atol=1e-5) or times.shape != (len(rows), 3)
            or not np.isfinite(times).all() or not (times > 0).all() or not (np.diff(times) < 0).all()):
        raise ValueError('Expected strictly ordered historical poses relative to the current frame')
    matrices = np.tile(np.eye(4, dtype='f'), (len(rows), 4, 1, 1))
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    matrices[..., :2, 3] = poses[..., :2]
    matrices[..., 0, 0], matrices[..., 1, 1] = c, c
    matrices[..., 0, 1], matrices[..., 1, 0] = -s, s
    x = dict(history_index=inverse, ego_to_current=torch.from_numpy(matrices),
             age=torch.from_numpy(times), history_valid=torch.ones_like(inverse, dtype=torch.bool))
    for k in ('ego_status', 'command'):
        x[k] = torch.tensor(np.stack([r[k] for r in rows]), dtype=torch.float32)
    for k, shape in teacher.SCHEMA.items():
        dtype = torch.float32 if k in ('K', 'ego2cam') else torch.float16
        x[k] = torch.empty(len(current), *shape, dtype=dtype)
        x['history_'+k] = torch.empty(len(extra), *shape, dtype=dtype)

    def read_one(key):
        data, size = fetch(key)
        if key in extra:
            dest = [('history_', extra.index(key))]
        else:
            dest = [('', i) for i, t in enumerate(current) if t == key]
        for prefix, i in dest:
            for k in teacher.SCHEMA:
                x[prefix+k][i].numpy()[:] = data[k]
        return size

    start = time.monotonic()
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            size = sum(pool.map(read_one, unique))
    else:
        size = sum(map(read_one, unique))
    return x, dict(read_bytes=size, unique_frames=len(unique), read_s=time.monotonic()-start)


def move_inputs(x, device):
    return {k: v if k.startswith('history_') and k[8:] in teacher.SCHEMA else v.to(device, non_blocking=True)
            for k, v in x.items()}


class Windows(torch.utils.data.Dataset):
    def __init__(self, split, gate=False):
        cfg = config()
        self.dataset = V4Dataset(dict(read(cfg['v4_config']), index=cfg['index']), split)
        self.split = split
        rows = read(WORK/f'{split}.json')
        self.records = [rows[i] for i in gate_indices()] if gate else rows
        self.table = {r['token']: r for r in old_rows(split)}
        stages = ['diagnostic', 'gate'] if gate else ['diagnostic', 'gate', 'full']
        for stage in stages:
            for r in read(CACHE/f'{stage}.json')['records']:
                if r['split'] == split:
                    if r['token'] in self.table:
                        raise ValueError(r['token'])
                    self.table[r['token']] = r

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return i

    def batch(self, indices):
        rows, labels = [], []
        for i in indices:
            row = self.records[i]
            token, history, target = self.dataset.record(row['index'])
            if token != row['token'] or token != self.dataset.tokens[row['index']]:
                raise ValueError(f'Index mismatch {token}')
            frame = history[-1]
            rows.append(dict(row, scope=(self.split, row['log']), ego_status=frame['ego_dynamic_state'],
                             command=frame['driving_command']))
            labels.append(i if self.split == 'val' else self.dataset.labels(row['index'], torch.from_numpy(target)))
        def fetch(key):
            if key[1] not in self.table:
                raise KeyError(key)
            return load(self.split, self.table[key[1]])
        x, stats = assemble(rows, fetch, workers=4)
        return x, default_collate(labels), stats
