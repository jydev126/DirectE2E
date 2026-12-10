"""Read-only V2-A labels; no online maps, tracks or point clouds."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from env.navsim.data import NavtrainDataset, lidar_depth_blocks


class NavtrainV2ADataset(NavtrainDataset):
    def __init__(self,index,data_root,split,cache,include_aux=True,load_depth=False):
        super().__init__(index,data_root,split)
        self.cache=Path(cache)
        self.include_aux=bool(include_aux)
        self.load_depth=bool(load_depth)
        manifest=json.loads((self.cache/'manifest.json').read_text())
        if not manifest['complete'] or manifest['frames']!=103288:
            raise ValueError('Incomplete V2-A cache')
        identity_path=self.cache/'identity.json'
        if hashlib.sha256(identity_path.read_bytes()).hexdigest()!=manifest['identity_sha256']:
            raise ValueError('Cache identity checksum mismatch')
        identity=json.loads(identity_path.read_text())
        with open(index,'rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=identity['index_sha256']:
            raise ValueError('Cache belongs to a different NAVSIM index')
        self.rows=np.array([i for i,s in enumerate(identity['splits']) if s==split])
        self.tokens=[identity['tokens'][i] for i in self.rows]
        if len(self.rows)!=len(self.ids): raise ValueError('Cache split mismatch')
        self.arrays=None

    def __getitem__(self,index):
        token,history,target=self.record(index)
        features,target=self.sample(token,history,target)
        if self.arrays is None:
            names=('future_boxes','future_valid','sdf','pseudo','pseudo_valid','has_valid_map','sample_weight')
            if self.include_aux:
                names=('semantics','det_boxes','det_valid_mask',*names)
            self.arrays={name:np.load(self.cache/(name+'.npy'),mmap_mode='r') for name in names}
            if (self.cache/'lane_dir.npy').exists():
                self.arrays['lane_dir']=np.load(self.cache/'lane_dir.npy',mmap_mode='r')
        labels={name:torch.as_tensor(np.array(array[self.rows[index]],copy=True)) for name,array in self.arrays.items()}
        labels['target']=target
        if self.load_depth:
            # Current frame (history index -1) LiDAR, projected with the rectified current-frame rig.
            labels['gt_depth']=torch.from_numpy(lidar_depth_blocks(
                self.blobs/history[-1]['lidar_path'],features['intrinsics'][-1].numpy(),features['camera_to_ego'][-1].numpy()))
        return features,labels
