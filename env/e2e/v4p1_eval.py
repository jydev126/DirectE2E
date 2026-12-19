"""P1 full EMA val export and offline temperature/weight scans on saved logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from env.e2e.v3_data import manifest, read, save, sha
from env.e2e.v3_official import NAMES, score_epoch
from env.e2e.v3_val import geometric_summary
from env.e2e.v4_runtime import move
from env.e2e.v4p1_runtime import CONFIG, config
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import geometric_targets
from mmdet3d.models.fbbev.planner_head.navsim_v4p1 import select
from mmdet3d.models.fbbev.planner_head.v4p1_losses import progress_targets


@torch.no_grad()
def export_batch(pred, x, y, rho):
    layer = pred['layers'][-1]
    poses = layer['traj_8']
    data = dict(index=y['index'], z_control=layer['z'], poses=poses, ego=x['ego_status'],
                y=geometric_targets(layer, y, x['ego_status']),
                ade=(poses[..., :2] - y['target'][:, None, :, :2]).norm(dim=-1).mean(-1))
    data.update({k: pred[k] for k in ('selected', 'z_safe', 'z_im', 'fixed', 'log_im',
                                      'progress', 'score', 'jerk_norm')})
    if 'z_prog' in pred:
        data.update(z_prog=pred['z_prog'], imitation=pred['imitation'],
                    **progress_targets(poses, y['target'], rho))
        data.update(zip(('z_road', 'z_col', 'z_hw'), pred['z_safe'].unbind(-1)))
    return {k: v.cpu().numpy() for k, v in data.items()}


def calibration(p, y):
    # 10 equal-width probability bins. Soft target means are empirical progress.
    err = p.astype(np.float64).ravel() - y.ravel()
    bins = np.minimum((10 * p.ravel()).astype(int), 9)
    sums = np.bincount(bins, weights=err, minlength=10)
    return dict(n=int(p.size), mae=float(np.abs(err).mean()), ece=float(np.abs(sums).sum() / p.size))


def slices(v, selected, metrics=None):
    result = {}
    d = v['D_GT']
    for key, mask in [('all', np.ones_like(d, bool)), ('D_GT<=2m', d <= 2), ('D_GT>2m', d > 2)]:
        rows = np.flatnonzero(mask)
        item = result[key] = dict(frames=len(rows))
        if not len(rows):
            continue
        idx = (rows, selected[rows])
        terminal = np.linalg.norm(v['poses'][idx][:, -1, :2], axis=-1)
        item.update(endpoint_over_2m=int((terminal > 2.).sum()), ADE=float(v['ade'][idx].mean()), road_col_safe=float(v['y'][idx][:, :2].all(-1).mean()),
                    all64=calibration(v['progress'][mask], v['target_prog'][mask]),
                    selected=calibration(v['progress'][idx], v['target_prog'][idx]))
        if metrics is not None:
            item.update(zip(NAMES, metrics[idx].mean(0, dtype=np.float64).tolist()))
    return result


def rescore(v, params):
    args = [torch.from_numpy(v[k]) for k in ('z_safe', 'z_im', 'z_prog', 'jerk_norm')]
    return select(*args, **params)['selected'].numpy()


@torch.no_grad()
def validate(model, loader, device, epoch, cfg, digest):
    rank, world = dist.get_rank(), dist.get_world_size()
    root = Path(cfg['eval_dir']) / f'epoch_{epoch}'
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    model.eval()
    chunks = []
    for batch in loader:
        x, y = move(batch, device)
        chunks.append(export_batch(model(x, return_details=True), x, y, cfg['rho']))
    part = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    if not all(np.isfinite(a).all() for a in part.values()):
        raise FloatingPointError('Nonfinite validation export')
    np.savez(root / f'rank{rank}.npz', **part)
    dist.barrier()
    if rank == 0:
        shards = []
        for i in range(world):
            with np.load(root / f'rank{i}.npz') as f:
                shards.append(dict(f))
        order = np.concatenate([s['index'] for s in shards]).argsort()
        v = {k: np.concatenate([s[k] for s in shards])[order] for k in part}
        np.testing.assert_array_equal(v['index'], np.arange(18179))
        np.testing.assert_array_equal(v['score'].argmax(1), v['selected'])
        assert v['poses'].shape == (18179, 64, 8, 3)
        np.savez(root / 'candidates.npz', tokens=np.asarray(loader.dataset.tokens), **v)
        summary = dict(epoch=epoch, checkpoint_sha256=digest,
                       manifest_sha256=sha(Path(cfg['manifests']) / 'val_manifest.json'),
                       candidates_sha256=sha(root / 'candidates.npz'), **geometric_summary(v))
        if 'z_prog' in v:
            summary.update(slices=slices(v, v['selected']), rho=cfg['rho'], inference=model.planner_head.energy_cfg)
        save(root / 'geometry.json', summary)
        print(json.dumps(summary), flush=True)
        for i in range(world):
            (root / f'rank{i}.npz').unlink()
    dist.barrier()


def scan(cfg, epoch, overrides, weights, official):
    root = Path(cfg['eval_dir']) / f'epoch_{epoch}'
    work = Path(cfg['work_dir']) / 'train'
    meta = read(root / 'geometry.json')
    assert meta['candidates_sha256'] == sha(root / 'candidates.npz')
    assert meta['checkpoint_sha256'] == sha(work / f'epoch_{epoch}.pth')
    assert meta['manifest_sha256'] == sha(Path(cfg['manifests']) / 'val_manifest.json')
    with np.load(root / 'candidates.npz') as data:
        v = dict(data)
    rows = manifest(cfg['manifests'], 'val')
    assert v['tokens'].tolist() == [r['token'] for r in rows]
    metrics = None
    if official:
        assert read(work / 'completed.json') == dict(epoch=12, updates=31920, ema_updates=31920)
        if not (root / 'official.json').exists():
            records = [r for r in read(cfg['metric_index'])['records'] if r['split'] == 'val']
            for r, row in zip(records, rows, strict=True):
                assert r['token'] == row['token'] and r['log'] == row['log'] and r['path'] == row['metric_cache']
            score_epoch(root, records, v['tokens'].tolist())
        info = read(root / 'official.json')
        assert info['sha256'] == sha(root / 'official.npz') and info['candidates_sha256'] == meta['candidates_sha256']
        with np.load(root / 'official.npz') as data:
            np.testing.assert_array_equal(data['tokens'], v['tokens'])
            np.testing.assert_array_equal(data['names'], NAMES)
            metrics = data['metrics']
    params = {**meta['inference'], **overrides}
    results = []
    for weight in weights or [params['w_prog']]:
        p = dict(params, w_prog=weight)
        idx = rescore(v, p)
        results.append(dict(inference=p, changes=int((idx != v['selected']).sum()), slices=slices(v, idx, metrics)))
    return dict(epoch=epoch, candidates_sha256=meta['candidates_sha256'], rho=meta['rho'],
                native=slices(v, v['selected'], metrics), scans=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=CONFIG)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--weights', nargs='+', type=float)
    parser.add_argument('--inference', type=json.loads, default={})
    parser.add_argument('--official', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    save(args.out, scan(config(args.config), args.epoch, args.inference, args.weights, args.official))
