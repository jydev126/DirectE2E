"""Evaluate the single validation-best V5-B EMA, retaining all 64 candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import pickle

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, identity, immutable_json, read
from env.e2e.summarize_navsim_epdms import check_rows, NAMES
from env.e2e.summarize_v4_navtest import load_rows
from env.e2e.v4_navtest import DEFAULT, N
from env.e2e.v5b_val import (FIELDS, SCORE_WORKERS, lead_box, update_curve, _official_one,
                             pack_candidates, merge_shards, oracle)

METHOD = 'v5b_best'
EQ = np.testing.assert_array_equal


def check_existing(out, ckpt, lock):
    """Always re-hash live bytes, including when an export is already complete."""
    live = digest(ckpt)
    if live != lock['sha256']:
        raise ValueError('The supplied checkpoint changed')
    path = out/'lock.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Stale checkpoint or output identity')
    frozen = out/'frozen.json'
    if frozen.exists():
        record = read(frozen)
        if (not path.is_file() or record['lock'] != lock or record['lock']['sha256'] != live
                or digest(out/'predictions.npz') != record['predictions_sha256']):
            raise ValueError('Stale frozen predictions')
    for i in range(4):
        part = out/f'rank_{i}.npz'
        meta = part.with_suffix('.json')
        if part.exists() or meta.exists() or frozen.exists():
            if not (part.is_file() and meta.is_file() and path.is_file()):
                raise ValueError('Incomplete navtest shard or missing identity')
            info = read(meta)
            if (info['checkpoint_sha256'] != live or info['binding'] != identity(lock)
                    or info['sha256'] != digest(part)):
                raise ValueError('Stale navtest shard')


def checkpoint(a, cfg):
    work = Path(cfg['work_dir'])/'train'
    result = read(work/'completed.json')
    if (a.ckpt.resolve() != (work/'best.ckpt').resolve() or digest(a.ckpt) != result['sha256']
            or Path(result['best_checkpoint']) != a.ckpt.resolve()):
        raise ValueError('Expected current validation best.ckpt')
    curve = []
    for i, row in enumerate(result['curve'], 1):
        assert i*2660 == row['step'] and row['slices']['all']['n'] == 18179
        assert row['val_score'] == row['metrics']['PDMS']
        folder = work/f'val/epoch_{i}'
        assert digest(folder/'scores.npz') == row['scores_sha256']
        assert [digest(folder/f'rank_{r}.npz') for r in range(4)] == row['candidates_sha256']
        _, stop = update_curve(curve, {k: v for k, v in row.items() if k != 'drop_count'})
        assert not stop or i == len(result['curve'])
    assert curve == result['curve'] == read(work/'curve.json')
    assert 0 < len(curve) <= cfg['epochs'] and (stop or len(curve) == cfg['epochs'])
    assert result['reason'] == ('three_consecutive_drops' if stop else 'epoch_limit')
    assert result['validation_sha256'] == digest(Path(__file__).with_name('v5b_val.py'))
    assert result['best'] == max(curve, key=lambda x: x['val_score'])
    return result


def output_lock(a, cfg):
    from env.e2e.v5b_train import require_gate, release
    work = Path(cfg['work_dir'])
    if a.out.resolve() != (Path(cfg['eval_dir'])/'navtest').resolve():
        raise ValueError('Unexpected navtest path')
    result = checkpoint(a, cfg)
    best = result['best']
    lock = dict(sha256=result['sha256'], epoch=best['epoch'], score=best['val_score'],
                source=digest(__file__), config=digest(a.config), metadata=digest(a.meta),
                release=digest(work/'train/release.json'), cache_identity=digest(work/'cache/identity.json'),
                raw=identity(read(a.v2/'identity.json')['raw']))
    check_existing(a.out, a.ckpt, lock)
    require_gate(a.config)
    if read(work/'train/release.json') != release(a.config, full=True):
        raise ValueError('Best release drift')
    return lock

def metadata(a, cfg):
    import yaml
    v4 = read(cfg['v4_config'])
    root = Path(v4['eval_dir'])/'navtest'
    ref = read(root/'epoch_8/lock.json')
    assert ref['sha256'] == cfg['v4_ema_sha256'] and ref['energy'] == v4['energy'] == DEFAULT
    assert ref['metadata_sha256'] == digest(a.meta)
    with np.load(a.meta) as f:
        data = dict(f)
    tokens, logs = data['tokens'], data['log_names']
    split = Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec = yaml.safe_load(split.read_text())
    assert len(tokens) == len(set(tokens)) == N and set(tokens) == set(spec['tokens'])
    assert len(set(logs)) == 136 and set(logs) == set(spec['log_names'])
    for s in ('train', 'val'):
        records = read(Path(cfg['manifests'])/(s+'_manifest.json'))['records']
        assert set(tokens).isdisjoint(r['token'] for r in records)
        assert set(logs).isdisjoint(r['log'] for r in records)
    return data


def frames(meta, cache, indices):
    """Load only the current frame for each token from the verified test logs."""
    root = Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/test'
    hashes = read(cache/'identity.json')['raw']
    result = {}
    for log in sorted(set(meta['log_names'][indices])):
        raw = (root/(log+'.pkl')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[log]
        wanted = indices[meta['log_names'][indices] == log]
        table = {f['token']:f for f in pickle.loads(raw)}
        for i in wanted:
            frame = table[meta['tokens'][i]]
            assert frame['log_name'] == log
            EQ(frame['lidar2ego'], np.eye(4))
            EQ(np.asarray(frame['ego_dynamic_state'][:2], np.float32), meta['velocity'][i])
            result[i] = frame
    assert len(result) == len(indices)
    return result



def export(a, cfg, lock):
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, default_collate
    from env.e2e.build_v5b_cache import FrozenDualTeacherExtractor, extract_frames
    from env.e2e.v5b_common import setup, planner_type, audit, verify_device_nodes, move, check_outputs
    from env.e2e.v5b_train import PackedDataset

    torch.set_grad_enabled(False)
    device, proof = setup()
    rank = device.index
    dist.init_process_group('gloo', timeout=timedelta(hours=6))
    work = Path(cfg['work_dir'])
    ck = torch.load(a.ckpt, weights_only=False, map_location='cpu')
    assert ck['config'] == cfg and ck['release'] == read(work/'train/release.json')
    assert ck['epoch'] == lock['epoch'] and ck['step'] == 2660*ck['epoch'] and ck['val_score'] == lock['score']
    net = planner_type()(read(cfg['v4_config'])['energy'])
    net.load_state_dict(ck['ema'], strict=True)
    net.to(device).eval()
    audit(net)
    data = PackedDataset(cfg, 'val')
    probe = np.arange(rank, 32, 4)
    batch, _ = next(iter(DataLoader(data, batch_size=8, sampler=probe)))
    replay = pack_candidates(net(**move(batch, device)))
    with np.load(work/f"train/val/epoch_{ck['epoch']}/rank_{rank}.npz") as f:
        EQ(f['index'][:8], probe)
        EQ(f['tokens'][:8], [data.records[i]['token'] for i in probe])
        for key, value in replay.items():
            EQ(f[key][:8], value)
    del data, ck
    meta = metadata(a, cfg)
    if rank == 0:
        immutable_json(a.out/'lock.json', lock)
    dist.barrier()
    dest = a.out/f'rank_{rank}.npz'
    ids = np.arange(rank, N, 4)
    if not dest.exists():
        teacher = FrozenDualTeacherExtractor(cfg['teachers'], device)
        records = frames(meta, a.v2, ids)
        blobs = Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test'
        features = extract_frames(teacher, blobs, (records[i] for i in ids))
        parts = []
        for start in range(0, len(ids), 8):
            inputs, distances = [], []
            for i in ids[start:start+8]:
                f = records[i]
                x = next(features)
                x.update(ego_status=np.asarray(f['ego_dynamic_state'], np.float32),
                         command=np.asarray(f['driving_command'], np.float32))
                inputs.append(x)
                lead = lead_box(f['anns'])
                distances.append(-1. if lead is None else float(lead[0]))
            result = net(**move(default_collate(inputs), device))
            if not check_outputs(result) or torch.cuda.max_memory_allocated() >= cfg['peak_gib']*2**30:
                raise RuntimeError('Invalid navtest forward or memory')
            parts.append(dict(lead_x=np.array(distances), **pack_candidates(result)))
            if start % 128 == 0:
                print('export', rank, start+len(inputs), len(ids), flush=True)
        if next(features, None) is not None or digest(a.ckpt) != lock['sha256']:
            raise ValueError('Feature or checkpoint mismatch at end of inference')
        proof.update(val_replayed=8, nodes=verify_device_nodes(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
        tmp = dest.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, index=ids, tokens=meta['tokens'][ids],
                                **{k: np.concatenate([part[k] for part in parts]) for k in parts[0]})
        tmp.replace(dest)
        atomic_json(dest.with_suffix('.json'), dict(proof=proof, sha256=digest(dest),
                    checkpoint_sha256=lock['sha256'], binding=identity(lock)))
    dist.barrier()
    check_existing(a.out, a.ckpt, lock)
    dist.destroy_process_group()


def score_v1(a, cfg, lock):
    from navsim.common.dataloader import MetricCacheLoader
    from env.e2e.v5b_common import verify_proofs
    meta = metadata(a, cfg)
    peers = [read(a.out/f'rank_{i}.json')['proof'] for i in range(4)]
    if not verify_proofs(peers) or not all(p['val_replayed'] == 8 for p in peers):
        raise ValueError('Invalid device proofs')
    data = merge_shards(a.out, meta['tokens'])
    tokens, logs, poses = data['tokens'], meta['log_names'], data['poses']
    paths = MetricCacheLoader(a.v1).metric_cache_paths
    assert set(paths) == set(tokens)
    assert all(Path(paths[t]).parent.name == t and Path(paths[t]).parents[2].name == log
               for t, log in zip(tokens, logs, strict=True))
    dest = a.out/'predictions.npz'
    if not (a.out/'frozen.json').exists():
        jobs = [(str(t), str(paths[t]), p) for t, p in zip(tokens, poses, strict=True)]
        with ProcessPoolExecutor(max_workers=SCORE_WORKERS) as pool:
            rows = list(pool.map(_official_one, jobs, chunksize=8))
        assert all(r['valid'] and r['token'] == t for t, r in zip(tokens, rows, strict=True))
        metrics = np.array([[r[k] for k in FIELDS] for r in rows])
        assert metrics.shape == (N, 7) and metrics.min() >= 0 and metrics.max() <= 1+1e-12
        expected = metrics[:, 0]*metrics[:, 1]*(5*metrics[:, 2]+5*metrics[:, 3]+2*metrics[:, 4])/12
        np.testing.assert_allclose(metrics[:, 6], expected, rtol=0, atol=1e-12)
        ade = np.linalg.norm(poses[..., :2]-meta['target'][..., :2].astype(float), axis=-1).mean(1)
        tmp = dest.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez_compressed(f, tokens=tokens, logs=logs, methods=[METHOD], poses=poses[:, None],
                                ade=ade[:, None], pdms=metrics[:, 6:7], selected=data['selected'][:, None],
                                speed=np.linalg.norm(meta['velocity'].astype(float), axis=1), metrics=metrics,
                                names=FIELDS, **{k: v for k, v in data.items()
                                                 if k not in ('index', 'tokens', 'poses', 'selected')})
        check_existing(a.out, a.ckpt, lock)
        tmp.replace(dest)
        immutable_json(a.out/'frozen.json', dict(predictions_sha256=digest(dest), methods=[METHOD],
                       lock=lock, selection='val PDMS', logs=136, frames=N,
                       pdms=dict(zip(FIELDS, metrics.mean(0).tolist()))))
    check_existing(a.out, a.ckpt, lock)
    with np.load(dest) as frozen:
        for k in ('candidates', 'z_im', 'z_safe', 'score', 'tokens'):
            EQ(data[k], frozen[k])
        EQ(frozen['selected'][:, 0], data['selected'])
        EQ(frozen['poses'][:, 0], poses)
        metrics = frozen['metrics']
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    oracle(a.out/'oracle', records, data, metrics, dict(lock=lock, metric_cache=identity(records)))



def verified(root, name):
    protocol = read(root/'protocol.json')
    check = read(root/'verified.json')
    ref = read(root/'reference/verified.json')
    assert check['binding'] == ref['binding'] == identity(protocol)
    assert ref['passed'] and len(ref['pairs']) == 4
    assert check['frames'] == N and check['logs'] == 136 and check['pdm_calls'] == N
    assert digest(root/'frozen.json') == protocol['frozen']
    frozen = read(root/'frozen.json')
    assert digest(root/'predictions.npz') == frozen['predictions_sha256'] == protocol['predictions']
    assert frozen['methods'] == [name] == protocol['methods']
    with np.load(root/'predictions.npz') as f:
        pred = dict(f)
    path = root/(name+'.csv')
    assert digest(path) == check['results'][name]['sha256']
    rows = load_rows(path,pred['tokens'])
    scores, report, _, _ = check_rows(rows, pred, 0)
    assert report['ec_pairs'] == 10040
    stats = ref['reference'][name]
    errors = [stats['max_raw_error'],stats['max_state_error']]
    lookup = {t:i for i,t in enumerate(pred['tokens'])}
    for log,(prev,now) in ref['pairs'].items():
        i = lookup[now]
        assert rows[i]['previous_token'] == prev and pred['logs'][i] == log
        errors.append(float(np.abs(scores[i]-[stats['second_frames'][now][k] for k in NAMES]).max()))
    assert np.isfinite(errors).all() and max(errors)<1e-12
    report['agent_max_error'] = max(errors)
    pred['epdms'] = scores[:,-1]
    return pred, report, protocol


def paired(x, y, logs):
    diff = x-y
    names, group = np.unique(logs, return_inverse=True)
    group = group.ravel()
    draw = np.random.default_rng(0).integers(len(names), size=(5000,len(names)))
    sample = np.bincount(group,weights=diff)[draw].sum(1)/np.bincount(group)[draw].sum(1)
    return dict(delta_pp=float(diff.mean()*100), ci95_pp=np.quantile(sample*100,[.025,.975]).tolist())


def summarize(a, cfg):
    base = Path(read(cfg['v4_config'])['eval_dir'])/'navtest/epdms_epoch_8'
    new, report, protocol = verified(a.out, METHOD)
    old, baseline, prior = verified(base, 'v4_epoch_8')
    assert read(base/'frozen.json')['input']['v4_epoch_8']['lock']['sha256'] == cfg['v4_ema_sha256']
    assert protocol['cache'] == prior['cache'] and protocol['source'] == prior['source']
    for k in ('tokens','logs'):
        EQ(new[k],old[k])
    assert round(baseline['pdms_v1']*100,2)==90.04 and round(baseline['EPDMS']*100,2)==89.32
    lock = read(a.out/'lock.json')
    assert read(a.out/'frozen.json')['lock'] == lock
    slices = {}
    logs = new['logs']
    for name, mask in [('all',new['speed']>=0), ('speed_ge_12',new['speed']>=12),
                       ('lead_gt_70',new['lead_x']>70)]:
        assert mask.any()
        row = dict(n=int(mask.sum()), logs=len(set(logs[mask])))
        for key in ('pdms','epdms'):
            x, y = new[key][mask].ravel(), old[key][mask].ravel()
            row[key] = dict(v5b=float(x.mean()*100), v4=float(y.mean()*100), **paired(x,y,logs[mask]))
        slices[name] = row
    assert slices['all']['n'] == N
    summary = dict(checkpoint=lock, split='navtest', paired=slices, v5b=report, v4=baseline,
                   oracle=read(a.out/'oracle/official.json'), source=digest(__file__), protocol=identity(protocol))
    atomic_json(a.out/'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    from env.e2e.v5b_common import config
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['check', 'export', 'score_v1', 'summarize'])
    for key in ('config', 'ckpt', 'meta', 'out', 'v1', 'v2'):
        p.add_argument('--'+key, type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or (args.stage != 'export' and os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise RuntimeError('Keep assertions enabled and score on CPU')
    cfg = config(args.config)
    lock = output_lock(args, cfg)
    if args.stage == 'check':
        print('Verified live best.ckpt', lock['sha256'], flush=True)
    elif args.stage == 'summarize':
        summarize(args, cfg)
    else:
        {'export': export, 'score_v1': score_v1}[args.stage](args, cfg, lock)
