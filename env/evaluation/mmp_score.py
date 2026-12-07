"""Native CR/CCR, explicitly non-official PDMS3 proxy, fixed slices and safety."""
import argparse
import collections
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from pyquaternion import Quaternion
from mmdet3d.datasets import build_dataset
from mmdet3d.models.fbbev.planner_head.metric_stp3 import PlanningMetric
from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry, headings, CENTER_OFFSET
from env.tests.mmp_gates import ROOT
from env.preprocess.build_nuscenes_mmp_cache import kinematics
from env.runtime import load_config
sys.path.insert(0, str(ROOT/'env/evaluation'))
import metrics

TAU_KIN = 1.4454009118
SLICE_DEFINITIONS = {
    'high_ekin': 'Constant-speed/yaw-rate extrapolation ADE >= train q75 = 1.4454009118 m',
    'turning': 'GT cumulative endpoint abs(y_3s) >= 2 m (equivalent to left/right derived Command)',
    'following_deceleration': 'v0 > 2 m/s AND [mean last two GT step speeds <= v0-2 m/s OR (current vehicle at x in [0,30] m, abs(y)<=3.5 m AND mean last two GT speeds <= v0-0.5 m/s)]',
    'near_road_edge': 'Valid map AND any GT vehicle body centre in the known rectangle/50m circle with SDF <= 2.5 m; centre offset=1.485793 m along smoothstep heading',
}


def distance(path):
    return float(np.linalg.norm(np.diff(np.vstack([np.zeros((1, 2)), path]), axis=0), axis=-1).sum())


def progress(records, name):
    gt = np.array([r['gt_distance'] for r in records])
    pred = np.array([r['conditions'][name]['distance'] for r in records])
    move = gt > 2.; ratio = pred[move]/gt[move]
    return dict(n=len(records), total_distance_ratio=float(pred.sum()/gt.sum()) if gt.sum() else None,
                moving_n=int(move.sum()), moving_ratio_mean=float(ratio.mean()) if len(ratio) else None,
                moving_ratio_quantiles=dict(zip(['p0','p10','p25','p50','p75','p90','p100'], np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]).tolist())) if len(ratio) else {},
                stationary_n=int((~move).sum()),
                stationary_mean_pred_distance=float(pred[~move].mean()) if (~move).any() else None,
                stationary_mean_pred_endpoint_displacement=float(np.mean([r['conditions'][name]['endpoint_displacement'] for r, m in zip(records, move) if not m])) if (~move).any() else None)


def summarize(records, name):
    keys = ['L2', 'CR', 'CCR', 'PDMS3', 'trajectory_shift']+[f'{m}_{h}' for m in ['L2','CR','CCR'] for h in [1,2,3]]
    return dict(n=len(records), **{key: float(np.mean([r['conditions'][name][key] for r in records])) if records else None for key in keys},
                progress=progress(records, name))


def slice_tags(info, gt, sdf, has_map):
    v0, _, ekin = kinematics(info, gt, np.ones(6, bool))
    speed = np.linalg.norm(np.diff(np.vstack([np.zeros((1,2)), gt]), axis=0),axis=-1)/.5
    global_boxes = np.asarray(info['ann_infos']['gt_boxes_3d_in_global']).reshape(-1,9)
    labels = np.asarray(info['ann_infos']['gt_labels_3d'])
    rot = Quaternion(info['ego2global_rotation']).rotation_matrix
    local = (global_boxes[:,:3]-np.asarray(info['ego2global_translation'])) @ rot
    front = ((local[:,0]>=0)&(local[:,0]<=30)&(np.abs(local[:,1])<=3.5)&np.isin(labels,[0,1,2,3,4,6,7])).any()
    path = torch.tensor(gt,dtype=torch.float32)[None,None]
    yaw = headings(path)
    center = path+torch.stack((yaw.cos(),yaw.sin()),-1)*CENTER_OFFSET
    norm = (center-center.new_tensor([-20.,-36.]))/72*2-1
    values = F.grid_sample(sdf[None,None],norm.reshape(1,-1,1,2),align_corners=False).flatten()
    xy = center.reshape(-1,2)
    known = ((xy[:,0]>=-19.875)&(xy[:,0]<=51.875)&(xy[:,1]>=-35.875)&(xy[:,1]<=35.875)&(xy.square().sum(-1)<=(50.-1.0565)**2))
    flags = dict(high_ekin=ekin>=TAU_KIN, turning=abs(gt[-1,1])>=2.,
                 following_deceleration=v0>2. and (speed[-2:].mean()<=v0-2. or (front and speed[-2:].mean()<=v0-.5)),
                 near_road_edge=bool(has_map and ((values<=2.5)&known).any()))
    return [key for key,value in flags.items() if value], ekin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--geometry',type=Path,default=Path('work_dirs/fb_mmp/val_geometry'))
    p.add_argument('--rank',type=int,default=0); p.add_argument('--shards',type=int,default=1)
    p.add_argument('--aggregate',action='store_true')
    a=p.parse_args(); os.chdir(ROOT); torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.aggregate:
        records=[]
        for file in sorted(a.out.glob('scores_rank*.jsonl')): records.extend(json.loads(x) for x in file.open())
        records.sort(key=lambda r:r['index'])
        assert len(records)==5119 and len({r['index'] for r in records})==5119
        rows=[]
        for file in sorted(a.predictions.glob('rank*.jsonl')): rows.extend(json.loads(x) for x in file.open())
        assert len(rows)==6019 and len({r['index'] for r in rows})==6019
        depth=collections.Counter()
        for row in rows: depth.update(row['depth'])
        names=list(records[0]['conditions']); slices={key:[r for r in records if key in r['slices']] for key in SLICE_DEFINITIONS}
        result=dict(protocol='Native BEV-Planner CR/CCR; PDMS3 is an uncalibrated 3s open-loop proxy, NOT official PDMS',
                    full_future_frames=5119, all_frames=6019,
                    conditions={name:summarize(records,name) for name in names},
                    multimodal={key:float(np.mean([r[key] for r in records])) for key in ['minADE','minFDE','safe_proposal_fraction','known_road_proposal_fraction']},
                    slices={key:dict(definition=SLICE_DEFINITIONS[key],conditions={name:summarize(group,name) for name in names}) for key,group in slices.items()},
                    overlap={x:{y:sum(x in r['slices'] and y in r['slices'] for r in records) for y in slices} for x in slices},
                    overlap_cardinality={str(n):sum(len(r['slices'])==n for r in records) for n in range(5)},
                    safety_definition='nc with online stopped exemption disabled AND dac AND dac_valid; unknown coverage is never counted safe; denominator=32 per complete-future frame',
                    depth=dict(count=depth['count'],MAE=depth['abs']/depth['count'],RMSE=(depth['squared']/depth['count'])**.5,AbsRel=depth['absrel']/depth['count']))
        (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); return
    rows=[]
    for file in sorted(a.predictions.glob('rank*.jsonl')): rows.extend(json.loads(x) for x in file.open())
    rows.sort(key=lambda x:x['index'])
    assert [r['index'] for r in rows]==list(range(6019)) and sum(all(r['valid_mask']) for r in rows)==5119
    cfg=load_config(ROOT/'configs/bev_next/bev_planner.py')
    # Preserve precisely the native map/collision labels, omit unused image/LiDAR decoding.
    steps={s.type:s for s in cfg.data.test.pipeline[0].transforms}
    cfg.data.test.pipeline=[steps['LoadVectorMap'],steps['LoadFutBoxInfo']]
    ds=build_dataset(dict(cfg.data.test,test_mode=True)); metrics.DATA=Path(cfg.data.test.data_root)
    maps=metrics.map_index(); metric=PlanningMetric()
    boxes=lru_cache(maxsize=16)(lambda i:metrics.box_dict(ds.data_infos[i]))
    meta=json.loads((a.geometry/'manifest.json').read_text()); assert meta['complete'] and meta['frames']==6019
    obbs=torch.load(a.geometry/'future_obbs.pt',map_location='cpu',weights_only=False)
    sdf=np.memmap(a.geometry/'drivable_sdf.dat',mode='r',dtype=np.float16,shape=(6019,288,288))
    with (a.out/f'scores_rank{a.rank}.jsonl').open('x',buffering=1) as f:
        for row in rows[a.rank::a.shards]:
            if not all(row['valid_mask']): continue
            i=row['index']; info=ds.data_infos[i]; assert row['token']==info['token']==meta['tokens'][i]
            sample=ds.get_data_info(i)
            # Native validation has identity BDA. Supply its metadata without
            # decoding images/point clouds solely to obtain collision labels.
            sample.update(ori_ego_pose=sample['ego_pose'].clone(),rotate_bda=0.,flip_dx=False,flip_dy=False)
            map_stage,box_stage=ds.pipeline.transforms
            sample=map_stage(sample)
            if not sample['has_valid_map']:
                # Do not let the native loader's Boston fallback enter metrics.
                from types import SimpleNamespace
                from mmcv.parallel import DataContainer
                sample['map_gt_labels_3d']=DataContainer(torch.empty(0,dtype=torch.long))
                sample['map_gt_bboxes_3d']=DataContainer(SimpleNamespace(fixed_num_sampled_points=torch.empty(0,20,2)),cpu_only=True)
            sample=box_stage(sample)
            def mask(key):
                value=sample[key]
                while not isinstance(value,torch.Tensor): value=value.data if hasattr(value,'data') else value[0]
                return value[None] if value.ndim==3 else value
            seg,seg_plus=mask('gt_fut_segmentations'),mask('gt_fut_segmentations_plus')
            gt=torch.tensor(row['gt'],dtype=torch.float32).reshape(1,6,2); gt_np=np.asarray(row['gt'])
            rot=Quaternion(info['ego2global_rotation']); origin=np.asarray(info['ego2global_translation'][:2])
            gt_global=np.vstack([np.zeros((1,2)),gt_np]) @ rot.rotation_matrix[:2,:2].T+origin
            assert all(ds.data_infos[q]['scene_token']==info['scene_token'] for q in range(i,i+7))
            actors=[metrics.actors_at([boxes(q) for q in range(i,i+7)],t) for t in metrics.GRID]
            baseline=np.asarray(row['conditions']['normal']); conditions={}
            for name,path in row['conditions'].items():
                trajectory=torch.tensor(path,dtype=torch.float32).reshape(1,6,2); score={}
                for h in (1,2,3):
                    n=2*h; score[f'L2_{h}']=float(metric.compute_L2(trajectory[0,:n],gt[0,:n]))
                    for key,segmentation in [('CR',seg),('CCR',seg_plus)]:
                        _,collision=metric.evaluate_coll(trajectory[:,:n],gt[:,:n],segmentation,index=[i],ignore_gt=False)
                        score[f'{key}_{h}']=100*float(collision.max())
                global_path=np.vstack([np.zeros((1,2)),path]) @ rot.rotation_matrix[:2,:2].T+origin
                score['PDMS3']=100*metrics.pdm3(global_path,gt_global,rot.yaw_pitch_roll[0],actors,maps[row['location']][0])['PDMS3']
                score['trajectory_shift']=float(np.linalg.norm(np.asarray(path)-baseline,axis=-1).mean())
                score['distance']=distance(path); score['endpoint_displacement']=float(np.linalg.norm(path[-1]))
                for key in ['L2','CR','CCR']: score[key]=float(np.mean([score[f'{key}_{h}'] for h in (1,2,3)]))
                conditions[name]=score
            proposals=torch.tensor(row['proposals'],dtype=torch.float32)[None]
            sdf_i=torch.from_numpy(np.array(sdf[i],dtype=np.float32))
            with torch.no_grad(): geo=safety_geometry(proposals,torch.ones(1,6,dtype=torch.bool),obbs['boxes'][i:i+1],obbs['valid_mask'][i:i+1],sdf_i[None],obbs['has_map'][i:i+1],exempt_stopped=False)
            error=np.linalg.norm(np.asarray(row['proposals'])-gt_np,axis=-1)
            tags,ekin=slice_tags(info,gt_np,sdf_i,bool(obbs['has_map'][i]))
            record=dict(index=i,token=row['token'],conditions=conditions,minADE=float(error.mean(-1).min()),minFDE=float(error[:,-1].min()),
                        gt_distance=distance(gt_np),safe_proposal_fraction=float((geo['nc']&geo['dac']&geo['dac_valid']).float().mean()),
                        known_road_proposal_fraction=float(geo['road_complete'].float().mean()),slices=tags,e_kin=ekin)
            f.write(json.dumps(record,allow_nan=False)+'\n')
            if i%100==a.rank: print('scored',a.rank,i,flush=True)


if __name__=='__main__': main()
