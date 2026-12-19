"""V4.1 row-aligned GT reader. No legacy GT directory is needed."""
from functools import lru_cache

import numpy as np
import torch
import os
from env.navsim.data import NavtrainDataset, lidar_depth_blocks
from . import geometry as geo
from .io import ROOT, read, sha


class V41Dataset(NavtrainDataset):
    def __init__(self, cfg, split):
        self.cache = ROOT
        self.root = ROOT/'geometry'
        index = ROOT/'navtrain.sqlite'
        release = read(ROOT/'release.json')
        if release['version'] != '4.1' or sha(self.root/'manifest.json') != release['manifest']:
            raise ValueError('Wrong V4.1 release')
        for name, digest in release['files'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('V4.1 identity mismatch: '+name)
        super().__init__(index, os.environ['OPENSCENE_DATA_ROOT'], split)
        self.load_depth = split == 'train'
        self.arrays = None
        rows = read(ROOT/'rows.json')
        self.rows = np.flatnonzero(np.array(rows['splits']) == split)
        self.tokens = [rows['tokens'][i] for i in self.rows]
        records = read(ROOT/(split+'_manifest.json'))['records']
        if len(self.ids) != len(self.rows) or self.tokens != [r['token'] for r in records]:
            raise ValueError('Split order differs')
        self.depth_subset = {i for i,r in enumerate(records) if r['reused_metric']} if split=='val' else set()
        road = read(self.root/'manifest.json')
        ident = read(self.root/'identity.json')
        assert road['passed'] and road['complete'] and road['binding']==sha(self.root/'identity.json')
        assert ident['shard_size']==256 and ident['future']=='all_per_step'
        assert ident['manifests'][split]==release['files'][split+'_manifest.json']
        assert road['frames']==103288 and road['stats']['all']['valid']==103288
        self.shards = road['shards']
        self.binding = road['binding']
        if (tuple(ident['extent']) != geo.EXTENT or tuple(ident['shape']) != geo.SHAPE
                or ident['resolution'] != geo.RESOLUTION or ident['geometry'] != sha(geo.__file__)):
            raise ValueError('Inconsistent road/future cache geometry')
        self.capacity = max(1, road['stats']['all']['max_boxes'])

    @lru_cache(maxsize=64)
    def shard_meta(self,k):
        path = self.root/'shards'/f'{k:04d}.json'
        assert sha(path)==self.shards[k]['metadata']
        meta = read(path)
        assert meta['binding']==self.binding and meta['start']==k*256
        assert meta['sha256']==self.shards[k]['sha256']
        return meta

    @lru_cache(maxsize=64)
    def road_shard(self,k):
        root = self.root/'shards'
        meta = self.shard_meta(k)
        grid = np.load(root/f'{k:04d}.npy',mmap_mode='r')
        if grid.shape[1:] != geo.SHAPE:
            raise ValueError('Wrong SDF shape')
        return grid,meta['valid']

    @lru_cache(maxsize=64)
    def future_shard(self,k):
        meta = self.shard_meta(k)
        assert meta['boxes']==self.shards[k]['boxes']
        boxes = np.load(self.root/'shards'/f'{k:04d}.boxes.npy',mmap_mode='r')
        ends = np.asarray(meta['counts'],dtype=np.int64).cumsum()
        assert boxes.shape==(ends[-1],5) and len(ends)==8*meta['frames']
        return boxes, np.r_[0, ends]

    def labels(self,index,target):
        if self.arrays is None:
            keys = ('pseudo','pseudo_valid','sample_weight')
            self.arrays = {k:np.load(self.cache/(k+'.npy'),mmap_mode='r') for k in keys}
        i = int(self.rows[index])
        y = {k:torch.from_numpy(np.array(a[i],copy=True)) for k,a in self.arrays.items()}
        road,valid = self.road_shard(i//256)
        boxes, offsets = self.future_shard(i//256)
        start = (i%256)*8
        steps = [boxes[offsets[t]:offsets[t+1]] for t in range(start,start+8)]
        future, mask = geo.padded(steps, max(1, max(map(len, steps))))
        if len(mask) > self.capacity:
            raise ValueError("Future count exceeds verified release maximum")
        y.update(future_boxes=torch.from_numpy(future),future_valid=torch.from_numpy(mask))
        y.update(target=target,index=torch.tensor(index),sdf=torch.from_numpy(road[i%256].astype(np.float32)),
                 has_valid_map=torch.tensor(valid[i%256]))
        return y

    def __getitem__(self,index):
        tok,history,target = self.record(index)
        assert tok==self.tokens[index]
        x,target = self.sample(tok,history,target)
        y = self.labels(index,target)
        if self.load_depth or index in self.depth_subset:
            y['gt_depth'] = torch.from_numpy(lidar_depth_blocks(
                self.blobs/history[-1]['lidar_path'],x['intrinsics'][-1].numpy(),x['camera_to_ego'][-1].numpy()))
        else:
            y['gt_depth'] = torch.zeros(8,16,44)
        return x,y



def collate_labels(rows):
    """Pad to the real batch maximum, including empty future frames."""
    size = max(len(y['future_boxes']) for y in rows)
    batch = []
    for y in rows:
        n = size - len(y['future_boxes'])
        if n:
            y = dict(y, future_boxes=torch.nn.functional.pad(y['future_boxes'], (0,0,0,0,0,n)),
                     future_valid=torch.nn.functional.pad(y['future_valid'], (0,0,0,n)))
        batch.append(y)
    return torch.utils.data.default_collate(batch)


def collate(samples):
    features, labels = zip(*samples)
    return torch.utils.data.default_collate(features), collate_labels(labels)
