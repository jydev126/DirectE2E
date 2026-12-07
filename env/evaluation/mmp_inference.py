"""Scene-sharded paired interventions and sparse-depth statistics for FB-MMP."""
import argparse
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from torch.utils.data import DataLoader, Dataset
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from env.tests.mmp_gates import config, ROOT
from env.runtime import digest


class Paired(Dataset):
    def __init__(self, ds, indexes):
        self.ds, self.indexes = ds, indexes
        groups = np.unique(ds.flag)
        self.donors = {}
        for i in indexes:
            info = ds.data_infos[i]
            seed = int(hashlib.sha256(info['token'].encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(seed)
            group = rng.choice(groups[groups != ds.flag[i]])
            self.donors[i] = int(rng.choice(np.flatnonzero(ds.flag == group)))

    def __len__(self): return len(self.indexes)
    def __getitem__(self, index):
        i = self.indexes[index]
        return self.ds[i], self.ds[self.donors[i]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--rank', required=True, type=int)
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    torch.cuda.set_device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = config()
    ds = build_dataset(dict(cfg.data.test, test_mode=True))
    assert len(ds) == 6019 and len(np.unique(ds.flag)) == 150
    indices = np.flatnonzero(np.isin(ds.flag, np.unique(ds.flag)[a.rank::a.shards])).tolist()
    pairs = Paired(ds, indices)
    loader = DataLoader(pairs, batch_size=1, num_workers=a.workers,
                        collate_fn=functools.partial(collate, samples_per_gpu=1))
    model = build_model(cfg.model)
    cp = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    assert cp.get('iter') == 10548 and cp.get('updates') == 21108
    model.load_state_dict(cp['state_dict'], strict=True)
    model.cuda(a.device).eval()
    states = {'normal': None, 'image_zero': None, 'image_shuffle': None}
    out = a.out/f'rank{a.rank}.jsonl'
    a.out.mkdir(parents=True, exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    meta = dict(checkpoint_sha256=digest(a.checkpoint), rank=a.rank, shards=a.shards, expected=indices,
                depth_decode='expectation over 118 LSS depth values 1 + 0.5*k; nearest valid pixel within 16x16')
    (a.out/f'rank{a.rank}.meta.json').write_text(json.dumps(meta)+'\n')
    start=time.monotonic()
    with torch.no_grad(), out.open('x', buffering=1) as f:
        for count, (target, donor) in enumerate(loader, 1):
            data = scatter(target, [a.device])[0]
            other = scatter(donor, [a.device])[0]
            i = indices[count-1]
            info = ds.data_infos[i]
            imgs, metas, command = data['img_inputs'], data['img_metas'], data['mmp_command']
            assert metas[0]['index'] == i
            row = dict(index=i, token=info['token'], scene_token=info['scene_token'],
                       scene=info['scene_name'], location=info['map_location'],
                       donor_index=pairs.donors[i], gt=data['mmp_gt'][0].cpu().tolist(),
                       valid_mask=data['mmp_valid'][0].cpu().tolist(), conditions={})
            normal = None
            for name in states:
                model.history_bev = states[name]
                image = imgs[0] if name == 'normal' else torch.zeros_like(imgs[0]) if name == 'image_zero' else other['img_inputs'][0]
                result = model.extract_img_bev_feat([image, *imgs[1:]], metas)
                states[name] = model.history_bev
                pred = model.planner_head(result['img_bev_feat'][0], command)
                row['conditions'][name] = pred['selected'][0].cpu().tolist()
                if name == 'normal':
                    normal = result
                    row['proposals'] = pred['layers'][-1]['traj'][0].cpu().tolist()
                    blind = model.planner_head(torch.zeros_like(result['img_bev_feat'][0]), command)
                    row['conditions']['bev_blind'] = blind['selected'][0].cpu().tolist()
            labels = data['gt_depth']
            b,n,h,w = labels.shape
            patches = labels.view(b,n,h//16,16,w//16,16).permute(0,1,2,4,3,5).reshape(b,n,h//16,w//16,256)
            truth = torch.where(patches>0, patches, torch.inf).amin(-1)
            probabilities = normal['depth']
            depth_values = torch.arange(118, device=probabilities.device, dtype=probabilities.dtype)*.5+1.
            prediction = (probabilities*depth_values[None,None,:,None,None]).sum(2)
            mask = (truth>=1.) & (truth<60.) & torch.isfinite(truth)
            error = prediction[mask]-truth[mask]
            row['depth'] = dict(count=int(mask.sum()), abs=float(error.abs().sum()), squared=float(error.square().sum()),
                                absrel=float((error.abs()/truth[mask]).sum()))
            f.write(json.dumps(row, allow_nan=False)+'\n')
            if count == 1 or count%100 == 0:
                print(a.rank, count, len(indices), time.monotonic()-start, flush=True)


if __name__ == '__main__': main()
