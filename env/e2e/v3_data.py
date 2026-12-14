"""Strict, read-only navtrain join. No simulator packages or metric payloads needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import torch
from env.navsim.v2a_data import NavtrainV2ADataset, lidar_depth_blocks


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest(root, split):
    n, logs = {'train': (85109, 978), 'val': (18179, 214)}[split]
    rows = read(Path(root) / f'{split}_manifest.json')['records']
    if (len(rows) != n or len({r['token'] for r in rows}) != n
            or len({r['log'] for r in rows}) != logs
            or any(r['split'] != split or r['index'] != i for i, r in enumerate(rows))):
        raise ValueError('Manifest mismatch: ' + split)
    return rows


class V3Dataset(NavtrainV2ADataset):
    def __init__(self, cfg, split):
        if split not in ('train', 'val'):
            raise ValueError(split)
        super().__init__(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], split,
                         cfg['cache'], include_aux=False, load_depth=split == 'train')
        rows = manifest(cfg['manifests'], split)
        if self.tokens != [r['token'] for r in rows]:
            raise ValueError('Split order differs')
        self.measure_depth = False
        self.depth_subset = {i for i, r in enumerate(rows) if r['reused_metric']} if split == 'val' else set()
        if split == 'val' and len(self.depth_subset) != 1069:
            raise ValueError('Expected the historical depth subset')

    def __getitem__(self, index):
        token, history, target = self.record(index)
        if token != self.tokens[index]:
            raise ValueError('Image/label join mismatch')
        features, target = self.sample(token, history, target)
        if self.arrays is None:
            names = ['future_boxes', 'future_valid', 'sdf', 'has_valid_map']
            if self.load_depth:
                names.extend(['pseudo', 'pseudo_valid', 'sample_weight'])
            self.arrays = {n: np.load(self.cache / (n + '.npy'), mmap_mode='r') for n in names}
        labels = {n: torch.from_numpy(np.array(a[self.rows[index]], copy=True)) for n, a in self.arrays.items()}
        labels.update(target=target, index=torch.tensor(index))
        if self.load_depth or (self.measure_depth and index in self.depth_subset):
            labels['gt_depth'] = torch.from_numpy(lidar_depth_blocks(
                self.blobs / history[-1]['lidar_path'], features['intrinsics'][-1].numpy(),
                features['camera_to_ego'][-1].numpy()))
        else:
            labels['gt_depth'] = torch.zeros(8, 16, 44)
        return features, labels


def audit(cfg):
    from mmdet3d.models.fbbev.planner_head.physical_potential_losses import references, GEOMETRY
    root = Path(cfg['cache'])
    ident = read(root / 'identity.json')
    assert read(root / 'manifest.json')['complete'] and list(GEOMETRY) == ident['geometry']
    assert sha(root / 'identity.json') == read(root / 'manifest.json')['identity_sha256']
    assert sha(cfg['index']) == ident['index_sha256']
    splits = np.asarray(ident['splits'])
    logs = {}
    bindings = {}
    for split in ('train', 'val'):
        rows = manifest(cfg['manifests'], split)
        bindings[split] = sha(Path(cfg['manifests']) / f'{split}_manifest.json')
        logs[split] = {r['log'] for r in rows}
        tokens = np.asarray(ident['tokens'])[splits == split].tolist()
        with sqlite3.connect(Path(cfg['index']).resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
            index_tokens = [r[0] for r in db.execute('select token from scenes where split=? order by rowid', (split,))]
        assert tokens == [r['token'] for r in rows] == index_tokens
    assert logs['train'].isdisjoint(logs['val']) and len(set(ident['tokens'])) == 103288
    names = ('sdf', 'future_boxes', 'future_valid', 'has_valid_map', 'targets')
    arrays = {n: np.load(root / (n + '.npy'), mmap_mode='r') for n in names}
    minima = []
    for i in range(0, 103288, 256):
        y = {n: torch.from_numpy(a[i:i+256].copy()).float() for n, a in arrays.items()}
        assert all(torch.isfinite(v).all() for v in y.values())
        road, col, hw, valid = references(y['targets'], y)
        dist = [road, col.masked_fill(~valid.unsqueeze(-2), torch.inf), hw.masked_fill(~valid, torch.inf)]
        minima.append(torch.stack([d.flatten(1).amin(1) for d in dist], 1).numpy())
    minima = np.concatenate(minima)
    result = dict(cache_identity=sha(root / 'identity.json'), index=ident['index_sha256'],
                  manifests=bindings, geometry=GEOMETRY, threshold_m=-.25, token_order_checked=True)
    for split in ('train', 'val', 'all'):
        a = minima if split == 'all' else minima[splits == split]
        masks = dict(zip(('road','col','hw'), (a < -.25).T))
        masks.update(road_or_col=(a[:, :2] < -.25).any(1), any=(a < -.25).any(1))
        result[split] = dict(frames=len(a), **{k: dict(count=int(v.sum()), fraction=float(v.mean())) for k,v in masks.items()})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('out')
    args = p.parse_args()
    torch.set_num_threads(4)
    result = audit(read(args.config))
    save(args.out, result)
    print(result)
