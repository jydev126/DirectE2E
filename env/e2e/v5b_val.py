"""Full V5-B validation, checkpoint selection, resume boundary and all-candidate attribution."""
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
import time

import numpy as np

from env.e2e.navsim_scorer_experiments import _official_one, FIELDS, NAMES

DROP_LIMIT = 3
SCORE_WORKERS = 44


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


def log_validation(writer, row):
    for k, v in row['metrics'].items():
        writer.add_scalar('val/'+k, v, row['step'])
    for key in ('val_score', 'drop_count'):
        writer.add_scalar('val/'+key, row[key], row['step'])
    for name, values in row['slices'].items():
        for key, value in values.items():
            writer.add_scalar(f'slices/{name}/{key}', value, row['step'])
    writer.flush()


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



def pack_candidates(result):
    """Keep the original FP32 winner and integer choice even if FP16 makes two scores tie."""
    def array(key):
        return result[key].detach().cpu().numpy()

    selected = array('selected')
    candidates = array('candidates')
    poses = array('poses')
    score = array('score')
    np.testing.assert_array_equal(score.argmax(1), selected)
    np.testing.assert_array_equal(candidates[np.arange(len(poses)), selected], poses)
    packed = dict(poses=poses, selected=selected.astype(np.uint8), candidates=candidates.astype(np.float16),
                  z_safe=array('z_safe').astype(np.float16), z_im=array('z_im').astype(np.float16),
                  score=score.astype(np.float16))
    check_candidates(packed)
    return packed


def check_candidates(data):
    n = len(data['poses'])
    for k, shape, dtype in (
            ('poses', (n, 8, 3), np.float32), ('selected', (n,), np.uint8),
            ('candidates', (n, 64, 8, 3), np.float16), ('z_safe', (n, 64, 3), np.float16),
            ('z_im', (n, 64), np.float16), ('score', (n, 64), np.float16)):
        arr = data[k]
        if arr.shape != shape or arr.dtype != dtype or not np.isfinite(arr).all():
            raise ValueError(f'Invalid candidate table {k}')
    sel = data['selected']
    if (sel >= 64).any():
        raise ValueError('Invalid selected index')
    idx = np.arange(n)
    np.testing.assert_array_equal(data['score'][idx, sel], data['score'].max(1))
    np.testing.assert_array_equal(data['poses'].astype(np.float16), data['candidates'][idx, sel])


def merge_shards(path, tokens):
    parts = []
    for rank in range(4):
        shard = path/f'rank_{rank}.npz'
        meta = read(shard.with_suffix('.json'))
        if meta['sha256'] != sha(shard):
            raise ValueError('Candidate shard drift')
        with np.load(shard, allow_pickle=False) as archive:
            part = dict(archive)
        ids = np.arange(rank, len(tokens), 4)
        np.testing.assert_array_equal(part['index'], ids)
        np.testing.assert_array_equal(part['tokens'], tokens[ids])
        check_candidates(part)
        parts.append(part)
    order = np.concatenate([p['index'] for p in parts]).argsort()
    return {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}


def validation_copy(ema):
    """Keep batch-eight GEMM shapes only where the PPU changes its reduction order.

    The larger leading dimension is safe for the visual maps, sampler and attention.
    The small trajectory MLPs below would otherwise move later depth queries. Never
    install the wrappers on the training model, EMA or saved state dictionary.
    """
    import copy
    import torch
    from torch import nn

    class GroupedLinear(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear

        def forward(self, x):
            if x.shape[0] <= 8:
                return self.linear(x)
            return torch.cat([self.linear(part) for part in x.split(8)], 0)

    if ema.training or torch.is_grad_enabled():
        raise RuntimeError('This scheduling change is for validation only')
    net = copy.deepcopy(ema)
    targets = [(name, module) for name, module in net.named_modules()
               if name.startswith(('layers.', 'scorer.')) and type(module) is nn.Linear
               and module.in_features >= 512 and module.out_features == 256]
    if len(targets) != 13:
        raise ValueError('Unexpected planner linear projections')
    for name, module in targets:
        net.set_submodule(name, GroupedLinear(module))
    return net.eval()


OUTPUTS = ('selected', 'poses', 'candidates', 'z_safe', 'z_im', 'score')


def val_batch():
    from env.e2e.v5b_common import WORK, verify_proofs
    probe = read(WORK/'val_probe.json')
    batch = probe['batch']
    if (batch not in (8, 32, 64) or probe['source'] != sha(__file__)
            or probe['gate'] != sha(WORK/'gate/summary.json')
            or not verify_proofs(probe['devices']) or any(
                not d['trials'][str(batch)]['exact'] for d in probe['devices'])):
        raise ValueError('Unverified validation batch')
    return batch


def batch_probe(path):
    """Use real gate inputs only. No update, no validation labels or model selection."""
    import torch
    from torch import distributed as dist
    from torch.utils.data import default_collate
    from env.e2e.v5b_common import WORK, config, move, setup, audit, verify_proofs
    from env.e2e.v5b_train import GATE_SHA, build
    from env.e2e.build_v5b_cache import CACHE, frame_path, load_frame, read_packed
    from env.navsim.data import NavtrainDataset

    cfg = config(path)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('gloo')
    if sha(WORK/'gate/summary.json') != GATE_SHA:
        raise ValueError('Wrong gate')
    ckpt = Path(read(cfg['v4_config'])['work_dir'])/'train/epoch_8.pth'
    model = build(cfg, ckpt).eval().requires_grad_(False)
    audit(model)
    model.to(device)
    ds = NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], 'train')
    records = read(CACHE/'gate_train.json')['records'][rank:256:4]
    samples = []
    for row in records:
        token, hist, _ = ds.record(row['index'])
        if token != row['token']:
            raise ValueError('Unexpected token')
        file = frame_path('train', token)
        x = read_packed(file, token)
        strict = load_frame(file, row['sha256'])
        for name, value in x.items():
            np.testing.assert_array_equal(value, strict[name])
        x.update(ego_status=np.asarray(hist[-1]['ego_dynamic_state'], np.float32),
                 command=np.asarray(hist[-1]['driving_command'], np.float32))
        samples.append(x)
    data = move(default_collate(samples), device)
    keys = OUTPUTS

    @torch.no_grad()
    def inference(net, batch):
        pieces = []
        for start in range(0, 64, batch):
            pred = net(**{k: t[start:start+batch] for k, t in data.items()})
            pieces.append({k: pred[k] for k in keys})
        return {k: torch.cat([p[k] for p in pieces]) for k in keys}

    def measure():
        ref = inference(model, 8)
        scheduled = validation_copy(model)
        times = {8: [], 32: [], 64: []}
        errors = {b: dict.fromkeys(keys, 0.) for b in times}
        direct = {}
        for batch in (32, 64):
            original = inference(model, batch)
            direct[batch] = {k: float((original[k]-ref[k]).abs().max()) for k in keys}
        for order in ((8, 32, 64), (64, 32, 8), (8, 64, 32)):
            for batch in order:
                torch.cuda.synchronize(device)
                start = time.monotonic()
                result = inference(model if batch == 8 else scheduled, batch)
                torch.cuda.synchronize(device)
                times[batch].append(time.monotonic()-start)
                for k in keys:
                    value = float((result[k]-ref[k]).abs().max())
                    if not math.isfinite(value):
                        raise FloatingPointError(k)
                    errors[batch][k] = max(errors[batch][k], value)
        if any(errors[8].values()):
            raise ValueError('Batch 8 is not repeatable')
        return times, errors, direct

    with torch.no_grad():
        if not all(layer.control.weight.count_nonzero() for layer in model.layers):
            raise ValueError('Expected trained V4 readouts')
        times, errors, direct = measure()
        # Exercise the learned geometry path as well as the intact V4 initialization.
        rng = torch.Generator().manual_seed(2026)
        for layer in [m.control for m in model.layers]+[model.sampler.geo_proj[-1]]:
            for param in layer.parameters():
                param.copy_(torch.randn(param.shape, generator=rng)*.012)
        _, active, direct_active = measure()
    trials = {str(b): dict(seconds=float(np.median(times[b])), warm=errors[b], active=active[b],
                           exact=not any(errors[b].values()) and not any(active[b].values())) for b in times}
    proof.update(trials=trials, native=direct, native_active=direct_active,
                 frames=len(records), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    peers = [None]*4
    dist.all_gather_object(peers, proof)
    if not verify_proofs(peers) or any(d['frames'] != 64 for d in peers):
        raise RuntimeError('Invalid validation probe')
    eligible = [b for b in trials if all(d['trials'][b]['exact'] for d in peers)]
    chosen = min(eligible, key=lambda b: max(d['trials'][b]['seconds'] for d in peers))
    if rank == 0:
        save(WORK/'val_probe.json', dict(batch=int(chosen), devices=peers, source=sha(__file__), gate=GATE_SHA))
        print('Validation forward', val_batch(), 'eligible', eligible, trials, flush=True)
    dist.destroy_process_group()


def score(cfg, path):
    if os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise RuntimeError('CPU scoring expected')
    records = val_records(cfg)
    base, speed = baseline(cfg, records)
    tokens = np.array([r['token'] for r in records])
    predictions = merge_shards(path, tokens)['poses']
    with ProcessPoolExecutor(max_workers=SCORE_WORKERS) as pool:
        leads = {}
        for mapping in pool.map(lead_distances, sorted({r['log'] for r in records})):
            leads.update(mapping)
        lead = np.array([leads[t] for t in tokens])
        metrics = np.array(list(pool.map(score_one, zip(records, predictions, strict=True), chunksize=8)))
    if metrics.shape != (18179, 7) or not np.isfinite(metrics).all():
        raise ValueError('Incomplete official scores')
    np.savez(path/'scores.npz', tokens=tokens, names=NAMES, metrics=metrics, speed=speed, lead_x=lead, v4=base)
    values = dict(zip(NAMES, metrics.mean(0).tolist()))
    slices = {}
    for key, mask in [('all', speed >= 0.), ('speed_ge_12', speed >= 12.), ('lead_gt_70', lead > 70.)]:
        a, b = float(metrics[mask, -1].mean()), float(base[mask].mean())
        slices[key] = dict(n=int(mask.sum()), pdms=a, v4_pdms=b, delta=a-b)
    save(path/'metrics.json', dict(val_score=values['PDMS'], metrics=values, slices=slices,
                                  candidates_sha256=[sha(path/f'rank_{i}.npz') for i in range(4)],
                                  scores_sha256=sha(path/'scores.npz')))


def save_checkpoint(dest, state):
    import torch
    tmp = dest.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(dest)


def restore_curve(out, state):
    curve = []
    for row in state['curve']:
        _, stop = update_curve(curve, {k: v for k, v in row.items() if k != 'drop_count'})
        if stop:
            raise ValueError('Cannot resume a stopped run')
    if (state['epoch'] != len(curve) or state['curve'] != curve
            or sha(out/'best.ckpt') != state['best_sha256']):
        raise ValueError('Inconsistent best/last or curve')
    save(out/'curve.json', curve)


def validate(net, ema, opt, loader, device, cfg, out, epoch, step, writer):
    import torch
    from torch import distributed as dist
    from env.e2e.v5b_common import move, check_outputs, verify_device_nodes
    path = out/'val'/f'epoch_{epoch}'
    path.mkdir(exist_ok=True, parents=True)
    rank = device.index
    parts = []
    with torch.no_grad():
        ema.eval()
        scheduled = validation_copy(ema) if loader.batch_size > 8 else ema
        for x, batch_ids in loader:
            batch = move(x, device)
            result = scheduled(**batch)
            if not parts and scheduled is not ema:
                # Reject any drift with the actual EMA weights at every epoch.
                for first in range(0, len(batch_ids), 8):
                    ref = ema(**{k: v[first:first+8] for k, v in batch.items()})
                    for key in OUTPUTS:
                        if not torch.equal(result[key][first:first+8], ref[key]):
                            raise ValueError(f'Validation batch drift: {epoch}/{rank}/{key}')
            if not check_outputs(result) or torch.cuda.max_memory_allocated() >= cfg['peak_gib']*2**30:
                raise RuntimeError('Validation numerical or memory failure')
            parts.append(dict(index=batch_ids.numpy(), **pack_candidates(result)))
        del scheduled
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tokens = [loader.dataset.records[i]['token'] for i in data['index']]
    shard = path/f'rank_{rank}.npz'
    np.savez_compressed(shard, tokens=tokens, **data)
    save(shard.with_suffix('.json'), dict(sha256=sha(shard), nodes=verify_device_nodes()))
    dist.barrier()
    if rank == 0:
        save(path/'config.json', cfg)
        subprocess.run([sys.executable, '-B', '-m', 'env.e2e.v5b_val', 'score', '--path', str(path)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'), check=True)
        curve_path = out/'curve.json'
        curve = read(curve_path) if curve_path.exists() else []
        record = dict(epoch=epoch, step=step, **read(path/'metrics.json'))
        improved, stop = update_curve(curve, record)
        best = out/'best.ckpt'
        state = dict(ema=ema.state_dict(), raw=net.state_dict(), epoch=epoch, step=step, config=cfg,
                     val_score=record['val_score'], release=read(out/'release.json'))
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(out/'last.ckpt', dict(**state, optimizer=opt.state_dict(),
                                             curve=curve, best_sha256=sha(best)))
        save(curve_path, curve)
        log_validation(writer, curve[-1])
        print(json.dumps(curve[-1]), flush=True)
        if stop or epoch == cfg['epochs']:
            save(out/'completed.json', dict(reason='three_consecutive_drops' if stop else 'epoch_limit',
                 validation_sha256=sha(__file__), best_checkpoint=str(best.resolve()), sha256=sha(best),
                 best=max(curve, key=lambda e: e['val_score']), curve=curve, last_sha256=sha(out/'last.ckpt')))
    dist.barrier()
    return (out/'completed.json').exists()


def all64_job(job):
    from env.navsim.eval_all64_pdms import _score_token_all64
    row, poses = job
    if sha(row['path']) != row['sha256']:
        raise ValueError('Metric cache drift')
    token, metrics = _score_token_all64((row['token'], row['path'], poses))
    if token != row['token'] or metrics.shape != (64, 7) or not np.isfinite(metrics).all():
        raise ValueError('Incomplete official candidate scores')
    return metrics


def oracle(path, records, data, selected_metrics, binding):
    """Use the V4 all-64 simulator. Restore the FP32 winner to compare with online selection."""
    tokens, sel = data['tokens'], data['selected']
    check_candidates(data)
    np.testing.assert_array_equal(tokens, [r['token'] for r in records])
    path.mkdir(parents=True, exist_ok=True)
    dest = path/'official.npz'
    meta = path/'official.json'
    if meta.exists():
        info = read(meta)
        if info['binding'] != binding or sha(dest) != info['sha256']:
            raise ValueError('Oracle identity mismatch')
        return info
    poses = data['candidates'].astype('f')
    idx = np.arange(len(sel))
    poses[idx, sel] = data['poses']
    scores = np.empty((len(tokens), 64, 7), np.float32)
    with ProcessPoolExecutor(max_workers=SCORE_WORKERS) as pool:
        for start in range(0, len(tokens), 512):
            block = slice(start, start+512)
            jobs = zip(records[block], poses[block], strict=True)
            scores[block] = np.stack(list(pool.map(all64_job, jobs, chunksize=4)))
            print(path, start+len(scores[block]), len(tokens), flush=True)
    err = float(np.abs(scores[idx, sel]-selected_metrics).max())
    if not math.isfinite(err) or err >= 1.e-6:
        raise ValueError(f'Selected proposal and online PDMS disagree: {err}')
    pdms = scores[..., -1].astype('d')
    selected, upper = pdms[idx, sel].mean(), pdms.max(1).mean()
    np.savez_compressed(dest, tokens=tokens, selected=sel, metrics=scores, names=NAMES)
    result = dict(frames=len(tokens), binding=binding, sha256=sha(dest), selected_max_error=err,
                  selected_pdms=float(selected), oracle_pdms=float(upper), gap_pp=float(100*(upper-selected)),
                  candidate_precision='fp16, selected fp32')
    save(meta, result)
    return result


def oracle_epochs(cfg, requested):
    work = Path(cfg['work_dir'])/'train'
    complete = read(work/'completed.json')
    best = complete['best']['epoch']
    if sha(work/'best.ckpt') != complete['sha256']:
        raise ValueError('Stale best checkpoint')
    epochs = set(requested or [e for e in cfg['oracle_epochs'] if e <= len(complete['curve'])]) | {best}
    rows = val_records(cfg)
    tokens = np.array([r['token'] for r in rows])
    summary = {}
    for epoch in sorted(epochs):
        if not 1 <= epoch <= len(complete['curve']):
            raise ValueError(f'Epoch {epoch} was not trained')
        record = complete['curve'][epoch-1]
        folder = work/f'val/epoch_{epoch}'
        if ([sha(folder/f'rank_{i}.npz') for i in range(4)] != record['candidates_sha256']
                or sha(folder/'scores.npz') != record['scores_sha256']):
            raise ValueError('Validation input drift')
        data = merge_shards(folder, tokens)
        with np.load(folder/'scores.npz') as ref:
            np.testing.assert_array_equal(ref['tokens'], tokens)
            binding = dict(record=record, release=sha(work/'release.json'), source=sha(__file__))
            summary[str(epoch)] = oracle(Path(cfg['eval_dir'])/f'epoch_{epoch}', rows, data,
                                         ref['metrics'], binding)
    save(Path(cfg['eval_dir'])/'oracle.json', dict(best_epoch=best, results=summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['score', 'oracle', 'batch_probe'])
    parser.add_argument('--path', required=True, type=Path)
    parser.add_argument('--epochs', type=int, nargs='+')
    args = parser.parse_args()
    if args.stage == 'batch_probe':
        batch_probe(args.path)
        sys.exit(0)
    if not __debug__ or os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise RuntimeError('CPU scoring with checks enabled is required')
    if args.stage == 'score':
        score(read(args.path/'config.json'), args.path)
    else:
        from env.e2e.v5b_common import config
        oracle_epochs(config(args.path), args.epochs)

