"""Evaluate the val-best EMA once. Annotations only define slices and interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, identity, immutable_json, read
from env.e2e.summarize_navsim_epdms import check_rows, NAMES
from env.e2e.summarize_v4_navtest import load_rows
from env.e2e.v4_navtest import DEFAULT, N
from env.e2e.v5a_val import FIELDS, lead_box, update_curve, requested_stop, _official_one

MASKS = ('lead', 'adjacent')
METHOD = 'v5a_best'
EQ = np.testing.assert_array_equal


def foreground(packed, ann):
    """Select valid patch centers inside actual oriented boxes, with no padding."""
    lead = lead_box(ann)
    adjacent = [b for b in ann['gt_boxes'] if 0 < b[0] <= 40 and 2 < abs(b[1]) <= 5.5]
    xyz = packed['ego_xyz'].astype(float)
    groups = ([] if lead is None else [lead], adjacent)
    masks = []
    for boxes in groups:
        mask = np.zeros(len(xyz), dtype=bool)
        for b in boxes:
            x, y, z = (xyz - b[:3]).T
            c, s = np.cos(b[6]), np.sin(b[6])
            mask |= ((np.abs(c*x+s*y) <= b[3]/2) & (np.abs(c*y-s*x) <= b[4]/2)
                     & (np.abs(z) <= b[5]/2))
        masks.append(mask & packed['valid_mask'])
    return (-1. if lead is None else float(lead[0])), np.stack(masks)


def checkpoint(a, cfg):
    work = Path(cfg['work_dir'])/'train'
    result = read(work/'completed.json')
    curve = []
    for i, row in enumerate(result['curve'], 1):
        assert i*2660 == row['step'] and row['slices']['all']['n'] == 18179
        assert row['val_score'] == row['metrics']['PDMS']
        assert digest(work/f'val/epoch_{i}/scores.npz') == row['scores_sha256']
        _, stop = update_curve(curve, {k:v for k,v in row.items() if k != 'drop_count'})
        assert not (stop or requested_stop(curve, work)) or i == len(result['curve'])
    assert curve == result['curve'] == read(work/'curve.json')
    assert len(curve) <= cfg['epochs']
    if requested_stop(curve, work):
        assert result['reason'] == 'user_requested_epoch_drop' and result['validation_exit'] == 90
        assert result['rule'] == read(work/'stop_if_epoch_drops.json')
        assert result['rule']['best_sha256'] == result['sha256']
        assert 'User-requested stop after complete validation, validation exit=90' in (work.parent/'train.log').read_text()
        assert sum(1 for _ in (work/'iterations.jsonl').open()) == curve[-1]['step']
    else:
        assert stop or len(curve) == cfg['epochs']
        assert result['reason'] == ('three_consecutive_drops' if stop else 'epoch_limit')
    assert result['validation_sha256'] == digest(Path(__file__).with_name('v5a_val.py'))
    assert result['best'] == max(curve, key=lambda x: x['val_score'])
    assert Path(result['best_checkpoint']) == a.ckpt.resolve()
    assert digest(a.ckpt) == result['sha256']
    return result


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


def paired_forward(net, x, masks):
    """Separately remove foreground tokens, then neutralize appearance at fixed geometry."""
    import torch
    from env.e2e.v5a_train import check_outputs
    valid = x['valid_mask']
    assert masks.dtype == torch.bool and not (masks & ~valid[:, None]).any()
    normal = net(**x)
    assert check_outputs(normal)
    chosen = normal['selected']
    batch = torch.arange(len(chosen), device=chosen.device)
    EQ(normal['poses'].cpu(), normal['candidates'][batch, chosen].cpu())
    EQ(chosen.cpu(), (normal['fixed'] + .1*normal['log_im']).argmax(1).cpu())
    out = {k:normal[k] for k in ('poses', 'selected')}
    out['patch_count'] = masks.sum(-1)
    out['patch_bits'] = np.packbits(masks.cpu().numpy(), axis=-1)
    for j, key in enumerate(MASKS):
        mask = masks[:, j]
        for mode in ('remove', 'feature'):
            if mode == 'remove':
                altered = dict(x, valid_mask=valid & ~mask)
            else:
                altered = dict(x, dino_feat=x['dino_feat'].masked_fill(mask[..., None], 0.))
            other = net(**altered)
            assert check_outputs(other)
            delta = (other['poses'] - normal['poses'])[..., :2].norm(dim=-1)
            fixed = other['candidates'][batch, chosen]
            prefix = key+'_'+mode+'_'
            out[prefix+'xy'] = delta.mean(1)
            out[prefix+'fde'] = delta[:, -1]
            out[prefix+'flip'] = other['selected'] != chosen
            out[prefix+'fixed_xy'] = (fixed-normal['poses'])[..., :2].norm(dim=-1).mean(1)
            # Freeze the original candidate trajectories to isolate the safety scorer.
            tokens = (net.vis_proj(altered['dino_feat'].float()), x['ego_xyz'], altered['valid_mask'])
            safe, _ = net.scorer(tokens, normal['candidates'], x['ego_status'], x['command'])
            out[prefix+'collision'] = (safe[..., 1].sigmoid()-normal['z_safe'][..., 1].sigmoid()).abs().mean(1)
            if mode == 'remove':
                out[key+'_poses'] = other['poses']
            for field in ('xy','fixed_xy','flip','collision'):
                assert not out[prefix+field][~mask.any(1)].any(), 'No-op intervention changed output'
    return {k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in out.items()}


def export(a, cfg):
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, default_collate
    from env.e2e.build_ego3d_cache import FrozenDualTeacherExtractor, images
    from env.e2e.v5a_common import setup, planner_type, audit, verify_device_nodes
    from env.e2e.v5a_train import PackedDataset, move, require_gate

    torch.set_grad_enabled(False)
    device, proof = setup()
    rank = device.index
    assert int(os.environ['WORLD_SIZE']) == 4
    dist.init_process_group('gloo', timeout=timedelta(hours=2))
    work = Path(cfg['work_dir'])
    require_gate(a.config)
    result = checkpoint(a, cfg)
    best = result['best']
    ck = torch.load(a.ckpt, weights_only=False, map_location='cpu')
    assert ck['config'] == cfg and ck['release'] == read(work/'gate/release.json') == read(work/'train/release.json')
    assert all(ck[k] == best[k] for k in ('epoch','step','val_score'))
    net = planner_type()(read(cfg['v4_config'])['energy'])
    net.load_state_dict(ck['ema'], strict=True)
    net.to(device).eval()
    audit(net)
    data = PackedDataset(cfg, 'val')
    probe = np.arange(rank, 32, 4)
    batch, _ = next(iter(DataLoader(data, batch_size=8, sampler=probe)))
    poses = net(**move(batch, device))['poses'].cpu().numpy()
    with np.load(work/f"train/val/epoch_{best['epoch']}/rank_{rank}.npz") as f:
        EQ(f['index'][:8], probe)
        EQ(f['tokens'][:8], [data.records[i]['token'] for i in probe])
        EQ(f['poses'][:8], poses)
    del data, ck
    meta = metadata(a, cfg)
    sys.path[:0] = ['work_dirs/v5a_runtime/packages', 'temp/v5a/ml-depth-pro-2-main/src']
    os.environ['HF_HUB_OFFLINE'] = '1'
    import timm
    import depth_pro_2
    binding = read(work/'cache/identity.json')
    for mod in (timm, depth_pro_2):
        files = sorted(Path(mod.__file__).parent.rglob('*.py'))
        assert hashlib.sha256(''.join(map(digest, files)).encode()).hexdigest() == binding[mod.__name__]
    teacher = FrozenDualTeacherExtractor(cfg['teachers'], device)
    ids = np.arange(rank, N, 4)
    blobs = Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test'
    lock = dict(sha256=result['sha256'], epoch=best['epoch'], score=best['val_score'],
                source=digest(__file__), config=digest(a.config), metadata=digest(a.meta),
                cache_identity=digest(work/'cache/identity.json'), raw=identity(read(a.v2/'identity.json')['raw']))
    if rank == 0:
        immutable_json(a.out/'lock.json', lock)
    dist.barrier()
    assert lock == read(a.out/'lock.json')
    records = frames(meta, a.v2, ids)
    proof.update(val_replayed=8, physical=rank+4)
    dist.barrier()
    dest = a.out/f'rank_{rank}.npz'
    if dest.exists() and dest.with_suffix('.json').exists():
        assert read(dest.with_suffix('.json'))['sha256'] == digest(dest)
        dist.barrier()
    else:
        parts = []
        for start in range(0, len(ids), 8):
            inputs, masks, distances = [], [], []
            for i in ids[start:start+8]:
                f = records[i]
                x, stats = teacher(*images(blobs, f))
                assert stats['kept'] > 0
                lead, mask = foreground(x, f['anns'])
                x.update(ego_status=np.asarray(f['ego_dynamic_state'], np.float32),
                         command=np.asarray(f['driving_command'], np.float32))
                masks.append(mask)
                inputs.append(x)
                distances.append(lead)
            part = paired_forward(net, move(default_collate(inputs), device),
                                  torch.as_tensor(np.stack(masks), device=device))
            part['lead_x'] = np.array(distances)
            parts.append(part)
            if start == 0:
                dist.barrier()
            if start % 128 == 0:
                print('export',rank,start+len(inputs),len(ids),flush=True)
        proof.update(nodes=verify_device_nodes(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
        assert proof['peak_gib'] < 27
        tmp = dest.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez(stream, index=ids, tokens=meta['tokens'][ids],
                     **{k:np.concatenate([part[k] for part in parts]) for k in parts[0]})
        tmp.replace(dest)
        atomic_json(dest.with_suffix('.json'), dict(proof=proof, sha256=digest(dest), binding=identity(lock)))
    dist.destroy_process_group()


def merge(a, cfg):
    meta = metadata(a, cfg)
    best = checkpoint(a, cfg)
    lock = read(a.out/'lock.json')
    assert lock['sha256'] == best['sha256'] and lock['metadata'] == digest(a.meta)
    assert lock['source'] == digest(__file__) and lock['config'] == digest(a.config)
    parts = []
    for i in range(4):
        path = a.out/f'rank_{i}.npz'
        info = read(path.with_suffix('.json'))
        assert info['sha256'] == digest(path) and info['binding'] == identity(lock)
        assert info['proof']['physical'] == i+4 and info['proof']['val_replayed'] == 8
        assert set(info['proof']['nodes']) == {f'/dev/alixpu_ppu{n}' for n in range(4,8)}
        with np.load(path) as f:
            EQ(f['index'], np.arange(i, N, 4))
            parts.append(dict(f))
    order = np.concatenate([part['index'] for part in parts]).argsort()
    data = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    EQ(data['tokens'], meta['tokens'])
    EQ(np.unpackbits(data['patch_bits'], axis=-1).sum(-1), data['patch_count'])
    assert all(np.isfinite(v).all() for k,v in data.items() if k != 'tokens')
    assert data['poses'].shape == (N,8,3)
    assert data['selected'].min() >= 0 and data['selected'].max() < 64
    return meta, data


def score_v1(a, cfg):
    from navsim.common.dataloader import MetricCacheLoader
    meta, data = merge(a, cfg)
    tokens, logs, poses = data['tokens'], meta['log_names'], data['poses']
    cache = MetricCacheLoader(a.v1).metric_cache_paths
    assert set(cache) == set(tokens)
    assert all(Path(cache[t]).parent.name == t and Path(cache[t]).parents[2].name == l
               for t,l in zip(tokens, logs, strict=True))
    def jobs(indices, trajectories):
        return [(str(tokens[i]), str(cache[tokens[i]]), trajectories[i]) for i in indices]

    def scores(indices, trajectories):
        rows = list(pool.map(_official_one, jobs(indices, trajectories), chunksize=8))
        assert all(r['valid'] and r['token'] == tokens[i] for i,r in zip(indices,rows,strict=True))
        m = np.array([[r[k] for k in FIELDS] for r in rows])
        assert m.shape == (len(indices),7) and m.min() >= 0 and m.max() <= 1+1e-12
        expected = m[:,0]*m[:,1]*(5*m[:,2]+5*m[:,3]+2*m[:,4])/12
        np.testing.assert_allclose(m[:,6], expected, rtol=0, atol=1e-12)
        return m

    with ProcessPoolExecutor(max_workers=24) as pool:
        probe = scores([0], poses)
        metrics = np.concatenate((probe, scores(range(1,N), poses)))
        interventions = {}
        for j, key in enumerate(MASKS):
            changed = np.flatnonzero(data['patch_count'][:,j] > 0)
            assert 0 < len(changed) < N
            masked = metrics[:,6].copy()
            masked[changed] = scores(changed, data[key+'_poses'])[:,6]
            interventions[key+'_pdms'] = masked
    ade = np.linalg.norm(poses[...,:2]-meta['target'][...,:2].astype(float), axis=-1).mean(1)
    path = a.out/'predictions.npz'
    with path.open('xb') as f:
        np.savez(f, tokens=tokens, logs=logs, methods=[METHOD], poses=poses[:,None],
                 ade=ade[:,None], pdms=metrics[:,6:7], selected=data['selected'][:,None],
                 speed=np.linalg.norm(meta['velocity'].astype(float),axis=1), metrics=metrics,
                 names=FIELDS, **interventions, **{k:v for k,v in data.items()
                 if k not in ('index','tokens','poses','selected')})
    immutable_json(a.out/'frozen.json', dict(predictions_sha256=digest(path), methods=[METHOD],
                   lock=read(a.out/'lock.json'), selection='val PDMS', logs=136, frames=N,
                   pdms=dict(zip(FIELDS, metrics.mean(0).tolist()))))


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
            row[key] = dict(v5a=float(x.mean()*100), v4=float(y.mean()*100), **paired(x,y,logs[mask]))
        slices[name] = row
    assert slices['all']['n'] == N
    occlusion = {}
    for j,key in enumerate(MASKS):
        count = new['patch_count'][:,j]
        m = count > 0
        record = dict(n=int(m.sum()), logs=len(set(logs[m])), mean_patches=float(count[m].mean()),
                      no_op=int((~m).sum()), p50_patches=float(np.median(count[m])))
        x,y = new[key+'_pdms'][m], new['pdms'][m,0]
        record['remove_pdms'] = dict(masked=float(100*x.mean()), intact=float(100*y.mean()),
                                     **paired(x,y,logs[m]))
        for mode in ('remove','feature'):
            fields = {k:new[key+'_'+mode+'_'+k] for k in ('xy','fixed_xy','fde','flip','collision')}
            assert all(not np.any(v[~m]) for v in fields.values())
            record[mode] = {k:float(v[m].mean()) for k,v in fields.items()}
            record[mode].update(p50_xy_m=float(np.median(fields['xy'][m])),
                                p95_xy_m=float(np.quantile(fields['xy'][m],.95)),
                                fraction_xy_gt_10cm=float((fields['xy'][m]>.1).mean()))
        occlusion[key] = record
    summary = dict(checkpoint=lock, split='navtest', paired=slices, occlusion=occlusion,
                   v5a=report, v4=baseline, source=digest(__file__), protocol=identity(protocol))
    atomic_json(a.out/'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['export','score_v1','summarize'])
    for key in ('config','ckpt','meta','out','v1','v2'):
        p.add_argument('--'+key, type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or (args.stage != 'export' and os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise RuntimeError('Keep assertions enabled and score on CPU')
    {'export':export,'score_v1':score_v1,'summarize':summarize}[args.stage](args,read(args.config))
