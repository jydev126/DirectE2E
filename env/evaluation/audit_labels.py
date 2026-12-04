"""Validate annotations independently from sensor poses and official split."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from pyquaternion import Quaternion
from nuscenes.utils import splits
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos

ROOT = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args=parser.parse_args()
report = {}
for split in ['train','val']:
    path = args.data_root/f'bev-next-nuscenes_infos_{split}.pkl'
    infos = IndexedSerializedInfos(str(path))
    meta = []
    for info in infos:
        rotation = Quaternion(info['ego2global_rotation']).rotation_matrix
        sensor = np.array(info['ego2global_translation'])+rotation @ np.array(info['lidar2ego_translation'])
        meta.append(dict(token=info['token'], prev=info['prev'], scene=info['scene_name'],
            pose=sensor, rotation=rotation, traj=np.cumsum(info['gt_ego_fut_trajs'],axis=0)[:6],
            mask=np.array(info['gt_ego_fut_masks'])[:6]))
    assert {m['scene'] for m in meta} == set(getattr(splits,split))
    largest=0.
    valid=0
    for i,m in enumerate(meta):
        expected=[]
        expected_mask=[]
        for h in range(1,7):
            j=min(i+h,len(meta)-1)
            ok=j==i+h and meta[j]['scene']==m['scene']
            if ok:
                expected.append((m['rotation'].T @ (meta[j]['pose']-m['pose']))[:2])
            else:
                expected.append(expected[-1] if expected else np.zeros(2))
            expected_mask.append(ok)
        assert np.array_equal(expected_mask,m['mask']), (split,i,'mask')
        error=float(np.max(np.abs(np.array(expected)-m['traj'])))
        largest=max(largest,error)
        assert error < 2e-5, (split,i,error)
        valid+=int(m['mask'].all())
        if i and m['scene']==meta[i-1]['scene']:
            assert m['prev']==meta[i-1]['token'], (split,i,'ordering')
    report[split]=dict(frames=len(meta),scenes=len({m['scene'] for m in meta}),valid=valid,
        max_trajectory_error_m=largest,official_split=True,scene_order=True)
    if split=='val':
        with path.open('rb') as f:
            raw=pickle.load(f)['infos']
        assert len(raw)==len(infos)
        fields=['gt_ego_fut_trajs','gt_ego_fut_masks','gt_ego_lcf_feat',
                'ego2global_rotation','ego2global_translation','lidar2ego_translation']
        for i,a in enumerate(raw):
            b=infos[i]
            assert a['token']==b['token']
            for key in fields:
                assert np.array_equal(a[key],b[key],equal_nan=True),(i,key)
        report[split]['original_pickle_vs_indexed_all_records']=True
    print(split,json.dumps(report[split]),flush=True)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(report,indent=2)+'\n')
