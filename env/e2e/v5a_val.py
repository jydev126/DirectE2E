"""Official v1.1 selected-path val PDMS. Scores are in [0,1], not percent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from env.e2e.navsim_scorer_experiments import _official_one, FIELDS, NAMES

DROP_LIMIT = 3


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def update_curve(curve, record):
    score = record['val_score']
    if not math.isfinite(score) or not 0 <= score <= 1 or record['epoch'] != len(curve)+1:
        raise ValueError('Invalid validation result')
    drops = 0
    if curve and score < curve[-1]['val_score']:
        drops = curve[-1]['drop_count']+1
    improved = not curve or score > max(r['val_score'] for r in curve)
    curve.append(dict(**record, drop_count=drops))
    return improved, drops >= DROP_LIMIT


def requested_stop(curve, work):
    policy = work/'stop_if_epoch_drops.json'
    if not policy.is_file() or len(curve) < 2:
        return False
    rule = read(policy)
    return (curve[-1]['epoch'] == rule['epoch'] and
            curve[-2]['val_score'] == rule['previous_score'] and
            curve[-1]['val_score'] < curve[-2]['val_score'])


def log_validation(writer, row):
    for k, v in row['metrics'].items():
        writer.add_scalar('val/'+k, v, row['step'])
    for key in ('val_score', 'drop_count'):
        writer.add_scalar('val/'+key, row[key], row['step'])
    for name, values in row['slices'].items():
        for key, value in values.items():
            writer.add_scalar(f'slices/{name}/{key}', value, row['step'])
    writer.flush()


def finish_requested_epoch(path):
    """A running DDP parent already imported the original three-drop rule.

    Only the fresh CPU subprocess sees a newly issued one-epoch override.
    Persist the real validation and exit with a dedicated status before
    the parent can enter another update. Never rewrite a launcher exit code.
    """
    work = path.parent.parent
    policy = work/'stop_if_epoch_drops.json'
    if not policy.is_file():
        return
    rule = read(policy)
    epoch = rule['epoch']
    if path.name != f'epoch_{epoch}':
        return
    curve = read(work/'curve.json')
    assert len(curve) == epoch-1 and curve[-1]['val_score'] == rule['previous_score']
    row = dict(epoch=epoch, step=epoch*2660, **read(path/'metrics.json'))
    improved, _ = update_curve(curve, row)
    if not requested_stop(curve, work):
        return
    assert not improved and row['slices']['all']['n'] == 18179
    assert row['scores_sha256'] == sha(path/'scores.npz')
    best = work/'best.ckpt'
    assert sha(best) == rule['best_sha256']
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(log_dir=str(work/'tb')) as writer:
        log_validation(writer, curve[-1])
    save(work/'curve.json', curve)
    print(json.dumps(curve[-1]), flush=True)
    save(work/'completed.json', dict(reason='user_requested_epoch_drop', rule=rule,
         validation_sha256=sha(__file__), best_checkpoint=str(best.resolve()), sha256=sha(best),
         best=max(curve, key=lambda e:e['val_score']), curve=curve, validation_exit=90))
    print('User-requested stop after complete validation, validation exit=90', flush=True)
    raise SystemExit(90)


def score_one(job):
    row, poses = job
    if sha(row['path']) != row['sha256']:
        raise ValueError('Metric cache drift')
    result = _official_one((row['token'], row['path'], poses))
    if result['token'] != row['token'] or not result['valid']:
        raise ValueError('Invalid metric result')
    return [float(result[k]) for k in FIELDS]


def lead_box(ann):
    """Nearest vehicle center in the forward ego corridor, evaluation only."""
    boxes = (b for b, t in zip(ann['gt_boxes'], ann['gt_names'], strict=True)
             if t in ('vehicle', 'car', 'bus', 'truck', 'trailer') and b[0] > 0. and abs(b[1]) <= 2.)
    return min(boxes, key=lambda b: b[0], default=None)


def lead_distances(name):
    path = Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(name+'.pkl')
    with path.open('rb') as f:
        frames = pickle.load(f)
    ret = {}
    for frame in frames:
        box = lead_box(frame['anns'])
        ret[frame['token']] = -1. if box is None else float(box[0])
    return ret


def val_records(cfg):
    v4 = read(cfg['v4_config'])
    rows = read(Path(cfg['manifests'])/'val_manifest.json')['records']
    records = [r for r in read(v4['metric_index'])['records'] if r['split'] == 'val']
    if len(rows) != 18179 or len(set(r['log'] for r in rows)) != 214:
        raise ValueError('Expected full validation split')
    for r, row in zip(records, rows, strict=True):
        if (r['token'], r['log'], r['path']) != (row['token'], row['log'], row['metric_cache']):
            raise ValueError('Metric index mismatch')
    return records


def baseline(cfg, records):
    root = Path(read(cfg['v4_config'])['eval_dir'])/'epoch_8'
    meta = read(root/'official.json')
    if (meta['checkpoint_sha256'] != cfg['v4_ema_sha256'] or sha(root/'official.npz') != meta['sha256']
            or sha(root/'candidates.npz') != meta['candidates_sha256']):
        raise ValueError('V4 baseline drift')
    tokens = [r['token'] for r in records]
    with np.load(root/'candidates.npz') as c, np.load(root/'official.npz') as m:
        if m['tokens'].tolist() != tokens or c['tokens'].tolist() != tokens or m['names'].tolist() != NAMES:
            raise ValueError('V4 token or metric order changed')
        selected = c['selected']
        scores = m['metrics'][np.arange(len(records)), selected, -1].astype('d')
        speed = np.linalg.norm(c['ego'][:, :2].astype('d'), axis=1)
    if abs(scores.mean() - meta['health']['selected']) > 1.e-9:
        raise ValueError('Baseline score mismatch')
    return scores, speed


def score(cfg, path):
    if os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise RuntimeError('CPU scoring expected')
    records = val_records(cfg)
    base, speed = baseline(cfg, records)
    tokens = np.array([r['token'] for r in records])
    predictions = np.empty((len(tokens), 8, 3), dtype='f')
    for i in range(4):
        with np.load(path/f'rank_{i}.npz') as part:
            ids = np.arange(i, len(tokens), 4)
            np.testing.assert_array_equal(part['index'], ids)
            np.testing.assert_array_equal(part['tokens'], tokens[ids])
            predictions[ids] = part['poses']
    with ProcessPoolExecutor(max_workers=24) as pool:
        leads = {}
        for mapping in pool.map(lead_distances, sorted({r['log'] for r in records})):
            leads.update(mapping)
        lead = np.array([leads[t] for t in tokens])
        jobs = zip(records, predictions, strict=True)
        metrics = np.array(list(pool.map(score_one, jobs, chunksize=8)))
    if metrics.shape != (18179, 7) or not np.isfinite(metrics).all():
        raise ValueError('Incomplete official scores')
    np.savez(path/'scores.npz', tokens=tokens, names=NAMES, metrics=metrics, speed=speed, lead_x=lead, v4=base)
    values = dict(zip(NAMES, metrics.mean(0).tolist()))
    slices = {}
    for key, mask in [('all', speed >= 0.), ('speed_ge_12', speed >= 12.), ('lead_gt_70', lead > 70.)]:
        slices[key] = dict(n=int(mask.sum()))
        if mask.any():
            a, b = float(metrics[mask, -1].mean()), float(base[mask].mean())
            slices[key].update(pdms=a, v4_pdms=b, delta=a-b)
    save(path/'metrics.json', dict(val_score=values['PDMS'], metrics=values, slices=slices,
                                   scores_sha256=sha(path/'scores.npz')))


def validate(ema, loader, device, cfg, out, epoch, step, writer):
    import torch
    from torch import distributed as dist
    from env.e2e.v5a_train import move
    path = out/'val'/f'epoch_{epoch}'
    path.mkdir(exist_ok=True, parents=True)
    rank = device.index
    indices, poses = [], []
    with torch.no_grad():
        ema.eval()
        for x, batch_ids in loader:
            result = ema(**move(x, device))
            indices.extend(batch_ids.tolist())
            poses.append(result['poses'].cpu().numpy())
    trajectories = np.concatenate(poses)
    if not np.isfinite(trajectories).all() or torch.cuda.max_memory_allocated() >= 27*2**30:
        raise RuntimeError('Validation numerical or memory failure')
    tokens = [loader.dataset.records[i]['token'] for i in indices]
    np.savez(path/f'rank_{rank}.npz', index=indices, tokens=tokens, poses=trajectories)
    dist.barrier()
    if rank == 0:
        save(path/'config.json', cfg)
        subprocess.run([sys.executable, '-m', 'env.e2e.v5a_val', '--path', str(path)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), check=True)
        curve_path = out/'curve.json'
        curve = read(curve_path) if curve_path.exists() else []
        record = dict(epoch=epoch, step=step, **read(path/'metrics.json'))
        improved, stop = update_curve(curve, record)
        best = out/'best.ckpt'
        if improved:
            tmp = best.with_suffix('.tmp')
            torch.save(dict(ema=ema.state_dict(), epoch=epoch, step=step, config=cfg,
                            val_score=record['val_score'], release=read(out/'release.json')), tmp)
            tmp.replace(best)
        save(curve_path, curve)
        log_validation(writer, curve[-1])
        print(json.dumps(curve[-1]), flush=True)
        if stop or epoch == cfg['epochs']:
            summary = dict(reason='three_consecutive_drops' if stop else 'epoch_limit',
                           validation_sha256=sha(__file__),
                           best_checkpoint=str(best.resolve()), sha256=sha(best),
                           best=max(curve, key=lambda e:e['val_score']), curve=curve)
            save(out/'completed.json', summary)
            print(json.dumps(summary), flush=True)
    dist.barrier()
    return read(out/'curve.json')[-1]['drop_count'] >= DROP_LIMIT


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', required=True, type=Path)
    args = parser.parse_args()
    score(read(args.path/'config.json'), args.path)
    finish_requested_epoch(args.path)
