"""Read-only V4 dataset. v2a row IDs and 256-row road shards share the same identity."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from env.e2e.v3_data import V3Dataset, read, sha
from env.navsim.v2a_data import lidar_depth_blocks


class V4Dataset(V3Dataset):
    def __init__(self,cfg,split):
        super().__init__(cfg,split)
        self.root = Path(cfg['road_cache'])
        road = read(self.root/'manifest.json')
        ident = read(self.root/'identity.json')
        assert road['passed'] and road['complete'] and road['binding']==sha(self.root/'identity.json')
        assert ident['row_identity']==sha(self.cache/'identity.json') and ident['shard_size']==256
        assert ident['manifests'][split]==sha(Path(cfg['manifests'])/f'{split}_manifest.json')
        assert road['frames']==103288 and road['stats']['all']['valid']==103288
        self.shards = road['shards']

    @lru_cache(maxsize=64)
    def road_shard(self,k):
        root = self.root/'shards'
        path = root/f'{k:04d}.json'
        assert sha(path)==self.shards[k]['metadata']
        meta = read(path)
        assert meta['start']==k*256 and meta['sha256']==self.shards[k]['sha256']
        return np.load(root/f'{k:04d}.npy',mmap_mode='r'),meta['valid']

    def labels(self,index,target):
        if self.arrays is None:
            keys = ('future_boxes','future_valid','pseudo','pseudo_valid','sample_weight')
            self.arrays = {k:np.load(self.cache/(k+'.npy'),mmap_mode='r') for k in keys}
        i = int(self.rows[index])
        y = {k:torch.from_numpy(np.array(a[i],copy=True)) for k,a in self.arrays.items()}
        road,valid = self.road_shard(i//256)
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

