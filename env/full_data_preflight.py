"""Build the exact full-dataset pipeline and check real training/validation frames."""
import argparse
from runtime import load_config, resolve
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=resolve,required=True)
args=parser.parse_args()
from pathlib import Path
import numpy as np
import os
from mmcv import Config
from mmdet3d.datasets import build_dataset

root=Path(__file__).resolve().parents[1]
os.chdir(root)
cfg=load_config(args.config)
train=build_dataset(cfg.data.train)
assert len(train)>0 and len(set(train.flag))>0
print("Full train dataset:",len(train),"samples,",len(set(train.flag)),"groups",flush=True)
for i in sorted({0,min(1,len(train)-1),min(1000,len(train)-1),len(train)-1}):
    row=train[i]
    images=row["img_inputs"][0].data if hasattr(row["img_inputs"][0],"data") else row["img_inputs"][0]
    assert tuple(images.shape)==(6,3,256,704), images.shape
    traj=row["gt_ego_fut_trajs"].data if hasattr(row["gt_ego_fut_trajs"],"data") else row["gt_ego_fut_trajs"]
    print("Train pipeline sample",i,tuple(images.shape), "trajectory shape",tuple(traj.shape),flush=True)
del train
val=build_dataset(cfg.data.val,dict(test_mode=True))
valid=sum(bool(np.asarray(info["gt_ego_fut_masks"])[:6].all()) for info in val.data_infos)
assert len(val)>0 and len(set(val.flag))>0 and valid>0
print("Full val dataset:",len(val),"samples,",len(set(val.flag)),"scenes,",valid,"scoreable",flush=True)
row=val[0]
assert "gt_fut_segmentations" in row and "gt_fut_segmentations_plus" in row
print("Validation real pipeline includes dynamic-agent and boundary ground truth.",flush=True)
