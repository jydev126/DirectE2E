"""Paired final-checkpoint blind tests on the ordered nuScenes validation split.

Run once per config/checkpoint. --limit is a preflight and is recorded as such.
Each condition owns its planner memory. Image interventions also own separate encoder
history; baseline, BEV blind and ego blind share the exact unmodified encoder output.
"""
import argparse
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

import numpy as np
import torch
from mmcv.parallel import collate, scatter
from torch.utils.data import DataLoader, Subset

from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.pipelines.loading import mmlabNormalize
from mmdet3d.models import build_model
from infer import ROOT, atomic_json, jsonify, load_config, resolve
from runtime import code_identity, digest


class PairedImages(torch.utils.data.Dataset):
    """Keep donor images in normal val preprocessing, but exclude the target scene."""
    def __init__(self, dataset, indexes, cfg):
        from bev_attribution import planning_dataset
        self.dataset, self.indexes = dataset, indexes
        self.donors = planning_dataset(cfg)
        self.donor_indices = {}
        groups = np.unique(dataset.flag)
        for i in indexes:
            info = dataset.data_infos[i]
            rng = np.random.default_rng(int(hashlib.sha256(info['token'].encode()).hexdigest()[:16], 16))
            group = rng.choice(groups[groups != dataset.flag[i]])
            self.donor_indices[i] = int(rng.choice(np.flatnonzero(dataset.flag == group)))

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, index):
        i = self.indexes[index]
        return self.dataset[i], self.donors[self.donor_indices[i]]


def local_scores(metric, prediction, gt, segmentations, index):
    """Native full-horizon collision flags, then native 1/2/3s prefix reductions."""
    scores = {}
    for h in (1, 2, 3):
        scores[f'L2_{h}s'] = metric.compute_L2(prediction[0, :2*h], gt[0, :2*h])
    for key, mask in zip(('CR', 'CCR'), segmentations):
        _, collision = metric.evaluate_coll(prediction, gt, mask, index=[index], ignore_gt=False)
        for h in (1, 2, 3):
            scores[f'{key}_{h}s'] = 100 * collision[:2*h].max().item()
    return scores


def run(args, cfg):
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    test_cfg = copy.deepcopy(cfg.data.test)
    test_cfg.test_mode = True
    ds = build_dataset(test_cfg)
    if (len(ds), len(np.unique(ds.flag))) != (6019, 150):
        raise ValueError('Expected the full 6019-frame, 150-scene nuScenes validation set')
    groups = np.unique(ds.flag)[args.rank::args.shards]
    indexes = np.flatnonzero(np.isin(ds.flag, groups)).tolist()
    if args.limit:
        indexes = indexes[:args.limit]
    paired = PairedImages(ds, indexes, cfg)
    loader = DataLoader(paired, batch_size=1, num_workers=args.workers,
                        collate_fn=functools.partial(collate, samples_per_gpu=1),
                        **({'prefetch_factor': 1} if args.workers else {}))
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    cp = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in cp['state_dict'].items()}, strict=True)
    del cp
    # Match BEVPlanner.forward_test, which enables history even for configs
    # that initialize do_history=False during training.
    model.do_history = True
    model.eval().cuda()
    if model.with_ego_status or model.planner_head.use_map_info:
        raise ValueError('Expected the camera-only BEV-Planner or ego-query configuration')
    image_models = {name: copy.deepcopy(model) for name in ('image_black', 'image_zero', 'image_shuffle')}
    heads = {'baseline': model.planner_head, 'bev_blind': copy.deepcopy(model.planner_head),
             **{name: branch.planner_head for name, branch in image_models.items()}}
    if model.planner_head.with_ego_status:
        if model.planner_head.ego_status_fusion != 'query':
            raise ValueError('Ego blind expects query-level ego state')
        heads['ego_blind'] = copy.deepcopy(model.planner_head)
    black = mmlabNormalize(np.zeros((1, 1, 3), np.uint8), **cfg.normalize_cfg).cuda()
    samples = args.out / 'predictions.jsonl'
    temp = samples.with_suffix('.tmp')
    start = time.monotonic()
    with torch.no_grad(), temp.open('x', buffering=1) as stream:
        for count, (batch, donor_batch) in enumerate(loader, 1):
            i = indexes[count-1]
            data = scatter(batch, [args.device])[0]
            meta = data['img_metas'][0]
            imgs = data['img_inputs'][0]
            assert meta[0]['index'] == i
            info = ds.data_infos[i]
            assert bool(meta[0]['start_of_sequence']) == (not bool(info['prev']))
            mask = torch.stack(data['gt_ego_fut_masks'][0])
            gt = torch.stack(data['gt_ego_fut_trajs'][0])
            command = data['gt_ego_fut_cmd'][0]
            ego = data['gt_ego_lcf_feat'][0]
            segs = [data[name][0] for name in ('gt_fut_segmentations', 'gt_fut_segmentations_plus')]
            clean = model.extract_img_bev_feat(imgs, meta)
            donor = scatter(donor_batch, [args.device])[0]
            donor_info = ds.data_infos[paired.donor_indices[i]]
            assert donor_info['scene_token'] != info['scene_token']
            interventions = dict(image_black=black.expand_as(imgs[0]).contiguous(),
                                 image_zero=torch.zeros_like(imgs[0]),
                                 image_shuffle=donor['img_inputs'][0][0])
            image_features = {name: branch.extract_img_bev_feat([interventions[name], *imgs[1:]], meta)
                              for name, branch in image_models.items()}
            # The final BEV list is newly allocated only on the blind branch.
            blank = dict(clean, img_bev_feat=[torch.zeros_like(t) for t in clean['img_bev_feat']])
            valid = bool(mask.all())
            assert valid == bool(np.all(info['gt_ego_fut_masks'][:6]))
            row = dict(index=i, scene_token=info['scene_token'], token=info['token'],
                       location=info['map_location'], valid=valid, gt=jsonify(gt[0]),
                       command=int(torch.stack(command).argmax()), conditions={},
                       image_shuffle_donor=dict(index=paired.donor_indices[i], token=donor_info['token'],
                                                scene_token=donor_info['scene_token']))
            for name, head in heads.items():
                features = {'bev_blind': blank, **image_features}.get(name, clean)
                state = [torch.zeros_like(e) for e in ego] if name == 'ego_blind' else ego
                outputs = head(features, state, command, data['gt_ego_his_trajs'][0],
                               data['gt_ego_fut_trajs'][0], img_metas=meta)
                pred = outputs['ego_fut_preds'][torch.stack(command).bool()].cumsum(dim=1)
                global_path = outputs['ego_trajs_in_global'][0]
                scores = local_scores(head.planning_metric, pred, gt, segs, i) if valid else {}
                if args.limit and valid:
                    native = head.get_bboxes(outputs, meta, gt_ego_fut_trajs=data['gt_ego_fut_trajs'][0],
                                             gt_ego_fut_cmd=command, gt_ego_fut_masks=data['gt_ego_fut_masks'][0],
                                             gt_fut_segmentations=segs[0], gt_fut_segmentations_plus=segs[1])[0]
                    for h in (1, 2, 3):
                        for key, src, scale in [('L2', 'plan_L2', 1), ('CR', 'plan_obj_box_col', 100),
                                                ('CCR', 'plan_obj_box_col_plus', 100)]:
                            assert scores[f'{key}_{h}s'] == scale * native['metric_dict'][f'{src}_{h}s']
                    torch.testing.assert_close(pred[0].cpu(), native['pred_ego_fut_trajs'], rtol=0, atol=0)
                row['conditions'][name] = dict(pred=jsonify(pred[0]), pred_global=jsonify(global_path), **scores)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            if count == 1 or count % 50 == 0 or i == indexes[-1]:
                print(f'{count}/{len(indexes)} elapsed {time.monotonic()-start:.1f}s', flush=True)
    os.replace(temp, samples)
    return list(heads)


def score(args, cfg, conditions):
    from pyquaternion import Quaternion
    from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
    import metrics

    rows = [json.loads(line) for line in (args.out / 'predictions.jsonl').open()]
    infos = IndexedSerializedInfos(cfg.data.test.ann_file)
    metrics.DATA = Path(cfg.data.test.data_root)
    maps = metrics.map_index()
    from functools import lru_cache
    boxes = lru_cache(maxsize=7)(lambda i: metrics.box_dict(infos[i]))
    seen = set()
    with (args.out / 'pdms3.jsonl').open('x') as output:
        for count, row in enumerate(rows, 1):
            i = row['index']
            info = infos[i]
            assert row['token'] == info['token'] and row['token'] not in seen
            seen.add(row['token'])
            if not row['valid']:
                continue
            assert infos[i+6]['scene_token'] == row['scene_token']
            rotation = Quaternion(info['ego2global_rotation'])
            origin = np.asarray(info['ego2global_translation'][:2])
            gt = np.vstack([np.zeros((1,2)), row['gt']]) @ rotation.rotation_matrix[:2, :2].T + origin
            frames = [boxes(j) for j in range(i, i+7)]
            actors = [metrics.actors_at(frames, t) for t in metrics.GRID]
            scores = {}
            for name, result in row['conditions'].items():
                path = np.asarray(result['pred_global'])
                assert np.linalg.norm(path[0] - origin) < 1e-2
                scores[name] = metrics.pdm3(path, gt, rotation.yaw_pitch_roll[0], actors,
                                            maps[row['location']][0])['PDMS3'] * 100
                result['PDMS3'] = scores[name]
            output.write(json.dumps(dict(token=row['token'], conditions=scores), allow_nan=False) + '\n')
            if count % 100 == 0:
                print('PDMS3', count, '/', len(rows), flush=True)
    return rows


def summarize(args, rows, conditions):
    valid = [r for r in rows if r['valid']]
    if not args.limit:
        assert len(rows) == 6019 and sorted(r['index'] for r in rows) == list(range(6019))
        assert len({r['token'] for r in rows}) == 6019 and len(valid) == 5119
        assert len({r['scene_token'] for r in rows}) == 150
    summary = {}
    for name in conditions:
        values = {key: float(np.mean([r['conditions'][name][key] for r in valid]))
                  for key in valid[0]['conditions'][name] if key not in ('pred', 'pred_global')}
        for key in ('L2', 'CR', 'CCR'):
            values[key] = float(np.mean([values[f'{key}_{h}s'] for h in (1, 2, 3)]))
        summary[name] = {'metrics': values}
    base = summary['baseline']['metrics']
    for result in summary.values():
        result['delta'] = {k: v-base[k] for k,v in result['metrics'].items()}
        result['relative_change_pct'] = {k: 100*(v-base[k])/base[k] if base[k] else None
                                          for k,v in result['metrics'].items()}
    atomic_json(args.out / 'summary.json', dict(full_val=not args.limit, frames=len(rows),
                valid_frames=len(valid), scenes=len({r['scene_token'] for r in rows}), conditions=summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=resolve)
    p.add_argument('--checkpoint', required=True, type=resolve)
    p.add_argument('--out', required=True, type=resolve)
    p.add_argument('--device', required=True, type=int)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--limit', type=int, default=0, help='Preflight frames per shard')
    p.add_argument('--shards', type=int, default=1, help='Disjoint scene workers on selected device')
    p.add_argument('--rank', type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    os.chdir(ROOT)
    if args.workers < 0 or args.limit < 0:
        p.error('--limit and --workers must be nonnegative')
    if not 1 <= args.shards <= 150:
        p.error('shards must be between 1 and 150')
    if args.rank is not None:
        if not 0 <= args.rank < args.shards:
            p.error('invalid rank')
        args.out = args.out / f'rank{args.rank}'
        args.out.mkdir(parents=True)
        cfg = load_config(args.config)
        conditions = run(args, cfg)
        score(args, cfg, conditions)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = load_config(args.config)
    annotation = Path(cfg.data.test.ann_file)
    provenance = dict(config=str(args.config), config_sha256=hashlib.sha256(cfg.pretty_text.encode()).hexdigest(),
                      checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
                      annotations={str(f):digest(f) for f in [annotation.with_suffix('.records'),
                                                                annotation.with_suffix('.record_index.npz')]},
                      device=args.device, limit=args.limit, code=code_identity(), argv=sys.argv)
    atomic_json(args.out / 'provenance.json', provenance)
    if args.shards == 1:
        args.rank = 0
        conditions = run(args, cfg)
        rows = score(args, cfg, conditions)
    else:
        processes, logs = [], []
        try:
            for rank in range(args.shards):
                log = (args.out / f'rank{rank}.log').open('w')
                logs.append(log)
                processes.append(subprocess.Popen([sys.executable, '-W', 'ignore', *sys.argv, '--rank', str(rank)],
                                                  stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                if any(p.returncode not in (None, 0) for p in processes):
                    raise RuntimeError('Shard failed; see rank logs')
                time.sleep(2)
            if any(p.returncode for p in processes):
                raise RuntimeError('Shard failed; see rank logs')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
            for log in logs:
                log.close()
        rows = []
        scene_ranks = {}
        for rank in range(args.shards):
            folder = args.out / f'rank{rank}'
            scored = {r['token']:r['conditions'] for r in map(json.loads, (folder/'pdms3.jsonl').read_text().splitlines())}
            for row in map(json.loads, (folder/'predictions.jsonl').read_text().splitlines()):
                assert scene_ranks.setdefault(row['scene_token'],rank) == rank
                if row['valid']:
                    values = scored.pop(row['token'])
                    for name,result in row['conditions'].items():
                        result['PDMS3'] = values[name]
                rows.append(row)
            assert not scored
        conditions = list(rows[0]['conditions'])
    summarize(args, rows, conditions)


if __name__ == '__main__':
    main()
