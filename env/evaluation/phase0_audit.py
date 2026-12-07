"""Read-only Phase 0 audit. No optimizer, no changes to production configs."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmcv.parallel import collate, scatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import ROOT, atomic_json, digest, load_config
from bev_attribution import planning_dataset, head_trajectory
from mmdet3d.models import build_model


def stats(t):
    x = t.detach().double().cpu()
    empty = (x.abs().sum(1) == 0)[0]
    border = torch.zeros_like(empty)
    border[:4] = border[-4:] = True
    border[:, :4] = border[:, -4:] = True
    return dict(shape=list(x.shape), mean=x.mean().item(), variance=x.var(unbiased=False).item(),
                norm=x.norm().item(), zero_cells=int(empty.sum()),
                border_zero_cells=int((empty & border).sum()))


def supplement(out, ds, result):
    low,high=result['low'],result['high']
    for branch in result['branches']:
        arrays=[np.load(out/f'{branch}_{i}.npz')['projection'] for i in [low,high]]
        zero=[np.abs(x).sum(1)[0]==0 for x in arrays]
        border=np.zeros_like(zero[0]);border[:4]=border[-4:]=True;border[:,:4]=border[:,-4:]=True
        result['branches'][branch]['pair']['projection_zero_mask_xor']=int(np.logical_xor(*zero).sum())
        result['branches'][branch]['pair']['projection_border_zero_mask_xor']=int((np.logical_xor(*zero)&border).sum())
    result['camera_exposure_offsets_seconds']={str(i):{name:(cam['timestamp']-ds.data_infos[i]['cams']['CAM_FRONT']['timestamp'])/1e6
        for name,cam in ds.data_infos[i]['cams'].items()} for i in [low,high]}
    atomic_json(out/'zero_audit.json',result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--supplement-only', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = load_config(a.config)
    ds = planning_dataset(cfg)
    if a.supplement_only:
        supplement(a.out,ds,json.loads((a.out/'zero_audit.json').read_text()))
        return
    candidates = []
    for group in np.unique(ds.flag):
        ids = np.flatnonzero(ds.flag == group).tolist()
        valid = [i for i in ids[4:] if np.all(ds.data_infos[i]['gt_ego_fut_masks'][:6])
                 and np.argmax(ds.data_infos[i]['gt_ego_fut_cmd']) == 2]
        if not valid:
            continue
        speed = {i:float(np.linalg.norm(ds.data_infos[i]['gt_ego_lcf_feat'][:2])) for i in valid}
        low, high = min(speed, key=speed.get), max(speed, key=speed.get)
        if speed[low] < .3 and speed[high] > 8:
            candidates.append((speed[high]-speed[low], ids, low, high, speed))
    if not candidates:
        raise ValueError('No same-scene stopped/high-speed straight pair after frame five')
    _, ids, low, high, speeds = max(candidates, key=lambda v:v[0])
    ids = ids[:ids.index(max(low, high))+1]
    model = build_model(cfg.model).eval().cuda()
    cp = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in cp['state_dict'].items()}, strict=True)
    del cp
    model.do_history = True
    assert not model.align_prev_bev and not model.with_ego_status and not model.planner_head.with_ego_status
    samples = [scatter(collate([ds[i]], samples_per_gpu=1), [0])[0] for i in ids]
    anchor = samples[0]['img_inputs'][0]
    orig_mlp = model.depth_net.get_mlp_input
    orig_projection = model.forward_projection.forward
    captures = {}
    def capture(_, inputs, output):
        captures['projection'] = output.detach()
    hook = model.forward_projection.register_forward_hook(capture)
    original_sample = torch.nn.functional.grid_sample
    def trace_sample(x, grid, *args, **kwargs):
        h, w = x.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing='ij')
        identity = torch.stack([xx, yy], -1)[None]
        captures['grid_identity_max'] = float((grid-identity).abs().max())
        captures['grid_outside'] = int((grid.abs() > 1).any(-1).sum())
        return original_sample(x, grid, *args, **kwargs)
    torch.nn.functional.grid_sample = trace_sample
    result = dict(config=a.config, checkpoint=a.checkpoint, checkpoint_sha256=digest(a.checkpoint),
                  source_sha256={str(f):digest(f) for f in [Path(__file__),
                      ROOT/'mmdet3d/datasets/pipelines/loading.py',
                      ROOT/'mmdet3d/models/fbbev/detectors/bev_planner.py',
                      ROOT/'mmdet3d/models/fbbev/planner_head/naive_planner.py']},
                  scene=ds.data_infos[low]['scene_name'], low=low, high=high,
                  pair_speeds={str(i):speeds[i] for i in [low,high]}, branches={})
    selected = {}
    with torch.no_grad():
        for branch in ['zero', 'freeze_mlp', 'freeze_projection', 'freeze_both']:
            model.history_bev = None
            model.planner_head.reset_memory()
            def fixed_mlp(rot, tran, *rest):
                return orig_mlp(anchor[1], anchor[2], *rest)
            def fixed_projection(params, *rest, **kwargs):
                return orig_projection([anchor[1], anchor[2], *params[2:]], *rest, **kwargs)
            model.depth_net.get_mlp_input = fixed_mlp if branch in ['freeze_mlp','freeze_both'] else orig_mlp
            model.forward_projection.forward = fixed_projection if branch in ['freeze_projection','freeze_both'] else orig_projection
            rows = []
            for i, data in zip(ids, samples):
                imgs, metas = data['img_inputs'][0], data['img_metas'][0]
                features = model.extract_img_bev_feat([torch.zeros_like(imgs[0]), *imgs[1:]], metas)
                bev = features['img_bev_feat'][0]
                pred = head_trajectory(model.planner_head, bev, data['gt_ego_lcf_feat'][0],
                                       data['gt_ego_fut_cmd'][0], metas)
                row = dict(index=i, token=ds.data_infos[i]['token'],
                           speed=float(np.linalg.norm(ds.data_infos[i]['gt_ego_lcf_feat'][:2])),
                           command=int(data['gt_ego_fut_cmd'][0][0].argmax()), pred=pred.cpu().tolist(),
                           bev=stats(bev), projection=stats(captures['projection']),
                           grid_identity_max=captures['grid_identity_max'], grid_outside=captures['grid_outside'],
                           rotation_change=float((imgs[1]-anchor[1]).abs().max()),
                           translation_change=float((imgs[2]-anchor[2]).abs().max()))
                rows.append(row)
                if i in (low,high):
                    selected[branch,i] = bev.cpu().clone()
                    np.savez_compressed(a.out/f'{branch}_{i}.npz', bev=bev.cpu().numpy(),
                                        projection=captures['projection'].cpu().numpy(),
                                        rotations=imgs[1].cpu().numpy(), translations=imgs[2].cpu().numpy())
            diff = selected[branch,high].double()-selected[branch,low].double()
            result['branches'][branch] = dict(rows=rows, pair=dict(l2=diff.norm().item(),
                rms=diff.square().mean().sqrt().item(), max=diff.abs().max().item(),
                relative_l2=diff.norm().item()/selected[branch,low].double().norm().item()))
            atomic_json(a.out/'zero_audit.json', result)
            print(branch, result['scene'], low,high,result['pair_speeds'],result['branches'][branch]['pair'], flush=True)
    hook.remove()
    torch.nn.functional.grid_sample = original_sample
    supplement(a.out,ds,result)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
