"""Score saved DirectE2E trajectories with the historical BEV-Planner CR/CCR protocol."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mmcv.parallel import DataContainer
from mmdet3d.datasets import build_dataset
from mmdet3d.models.fbbev.planner_head.metric_stp3 import PlanningMetric
from env.runtime import load_config

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--predictions', type=Path, required=True)
p.add_argument('--rank', type=int, required=True)
p.add_argument('--shards', type=int, default=4)
p.add_argument('--preflight', action='store_true')
p.add_argument('--available-horizons', action='store_true', help='Score each available whole-second horizon, including truncated futures')
a = p.parse_args()
torch.set_num_threads(2)
files = [np.load(a.predictions / f'rank{i}.npz', allow_pickle=False) for i in range(4)]
d = {k: np.concatenate([f[k] for f in files]) for k in ('index', 'token', 'poses', 'target', 'valid')}
order = np.argsort(d['index']); d = {k:v[order] for k,v in d.items()}
assert len(d['index']) == (32 if a.preflight else 6019)
assert np.array_equal(d['index'], np.arange(len(d['index'])))
cfg = load_config(Path('configs/bev_next/bev_planner.py'))
steps = {s.type:s for s in cfg.data.test.pipeline[0].transforms}
cfg.data.test.pipeline = [steps['LoadVectorMap'], steps['LoadFutBoxInfo']]
ds = build_dataset(dict(cfg.data.test, test_mode=True))
metric = PlanningMetric()
out = a.predictions / f'{"native_available" if a.available_horizons else "native"}_rank{a.rank}.jsonl'
with out.open('x', buffering=1) as f:
    for i in range(a.rank, len(d['index']), a.shards):
        valid = d['valid'][i].astype(bool).reshape(-1)
        n_valid = int(np.cumprod(valid).sum())
        if not a.available_horizons and n_valid != 6:
            continue
        if a.available_horizons and n_valid < 2:
            continue
        assert d['token'][i] == ds.data_infos[i]['token']
        gt_check = np.cumsum(np.asarray(ds.data_infos[i]['gt_ego_fut_trajs'], dtype=np.float32), axis=0)[:6]
        assert np.allclose(d['target'][i, :, :2], gt_check, atol=1e-5, rtol=0)
        sample = ds.get_data_info(i)
        sample.update(ori_ego_pose=sample['ego_pose'].clone(), rotate_bda=0., flip_dx=False, flip_dy=False)
        sample = ds.pipeline.transforms[0](sample)
        if not sample['has_valid_map']:
            sample['map_gt_labels_3d'] = DataContainer(torch.empty(0,dtype=torch.long))
            sample['map_gt_bboxes_3d'] = DataContainer(SimpleNamespace(fixed_num_sampled_points=torch.empty(0,20,2)),cpu_only=True)
        sample = ds.pipeline.transforms[1](sample)
        def mask(key):
            value = sample[key]
            while not isinstance(value, torch.Tensor):
                value = value.data if hasattr(value, 'data') else value[0]
            return value[None] if value.ndim == 3 else value
        pred = torch.tensor(d['poses'][i,:,:2], dtype=torch.float32)[None]
        gt = torch.tensor(d['target'][i,:,:2], dtype=torch.float32)[None]
        result = dict(index=i, token=str(d['token'][i]))
        for h in (1,2,3):
            n = 2*h
            if n > n_valid:
                continue
            result[f'L2_{h}'] = float(metric.compute_L2(pred[0,:n], gt[0,:n]))
            for key, segment in [('CR',mask('gt_fut_segmentations')), ('CCR',mask('gt_fut_segmentations_plus'))]:
                _, collision = metric.evaluate_coll(pred[:,:n], gt[:,:n], segment, index=[i], ignore_gt=False)
                result[f'{key}_{h}'] = 100*float(collision.max())
        f.write(json.dumps(result, allow_nan=False)+'\n')
        if i % 400 == a.rank:
            print(f'rank={a.rank} index={i}', flush=True)
print(f'rank={a.rank} done', flush=True)
