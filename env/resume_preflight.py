"""Validate indexed train data and the deterministic sampler resume position."""
import os, time, argparse, torch
from runtime import configure_training_batch, load_config, resolve
from pathlib import Path
import numpy as np
from mmcv import Config
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.samplers.infinite_group_each_sample_in_batch_sampler import InfiniteGroupEachSampleInBatchSampler

root=Path(__file__).resolve().parents[1]
os.chdir(root)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=resolve,required=True)
parser.add_argument('--checkpoint',type=resolve,required=True)
parser.add_argument('--world-size',type=int,required=True)
args=parser.parse_args()
cfg=load_config(args.config)
configure_training_batch(cfg,args.world_size)
checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
step=checkpoint.get('meta',{}).get('iter',checkpoint.get('iter'))
assert isinstance(step,int) and step>=0
del checkpoint
assert cfg.data.samples_per_gpu>0
assert step<=cfg.runner.max_iters
start=time.monotonic()
ds=build_dataset(cfg.data.train)
assert len(ds)>0
assert ds.data_infos.starts[0]
print("Indexed dataset build seconds",round(time.monotonic()-start,2),"samples",len(ds),"groups",len(set(ds.flag)),flush=True)
for rank in range(args.world_size):
    def new():
        return InfiniteGroupEachSampleInBatchSampler(ds,batch_size=cfg.data.samples_per_gpu,world_size=args.world_size,rank=rank,seed=0)
    sampler=new()
    it=iter(sampler)
    for _ in range(step):
        next(it)
    expected=next(it)
    sampler=new()
    it=iter(sampler)
    for _ in range(step):
        next(it)
    assert next(iter(sampler))==expected
    print("rank",rank,"resumed next indices",expected,flush=True)
for i in sorted({0,min(1,len(ds)-1),min(1000,len(ds)-1),len(ds)-1}):
    row=ds[i]
    assert row["img_inputs"][0].shape==(6,3,256,704)
    assert row["gt_ego_fut_trajs"].data.shape==(6,2)
print("Real indexed data loading and sampler restore verified.",flush=True)
