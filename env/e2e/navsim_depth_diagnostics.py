"""Paired frozen NAVSIM validation inference and independent official calibration data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import subprocess
import sys
import time
import zlib

import numpy as np


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(args):
    import yaml
    groups, train_tokens = {}, set()
    with sqlite3.connect(args.index.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        for tok, in db.execute("SELECT token FROM scenes WHERE split='train'"):
            train_tokens.add(tok)
        for idx, (tok, blob) in enumerate(db.execute("SELECT token,data FROM scenes WHERE split='val' ORDER BY rowid")):
            hist, _ = pickle.loads(zlib.decompress(blob))
            log = hist[-1]['cams']['CAM_F0']['data_path'].split('/')[0]
            groups.setdefault(log, []).append(dict(index=idx, token=tok, log=log))
    test_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    test = yaml.safe_load(test_path.read_text())
    records = []
    for log, rows in sorted(groups.items()):
        ids = sorted(set(min(len(rows)-1, int((j+.5)*len(rows)/args.per_log)) for j in range(args.per_log)))
        records.extend(rows[i] for i in ids)
    tokens = {r['token'] for r in records}
    assert len(tokens) == len(records)
    assert not tokens & train_tokens and not tokens & set(test['tokens'])
    assert not set(groups) & set(test['log_names'])
    result = dict(records=records, samples=len(records), logs=len(groups), per_log=args.per_log,
                  selection='fixed within-log midpoint quantiles, independent of model/labels',
                  index_sha256=digest(args.index), train_overlap=0, navtest_overlap=0,
                  navtest_log_overlap=0, source_sha256=digest(__file__))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}), flush=True)


def cache(args):
    from env.navsim.evaluate import check_cache
    records = json.loads(args.manifest.read_text())['records']
    if args.limit:
        records = records[:args.limit]
    tokens = [r['token'] for r in records]
    logs = sorted({r['log'] for r in records})
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'navsim.planning.script.run_metric_caching',
           'train_test_split=navtrain', 'worker=single_machine_thread_pool',
           'worker.use_process_pool=true', f'worker.max_workers={args.workers}',
           'train_test_split.scene_filter.tokens='+json.dumps(tokens),
           'train_test_split.scene_filter.log_names='+json.dumps(logs),
           'cache.cache_path='+json.dumps(str(args.out.resolve())),
           'output_dir='+json.dumps(str((args.out/'hydra').resolve()))]
    subprocess.run(cmd, check=True)
    summary = check_cache(args.out, set(tokens))
    summary['manifest_sha256'] = digest(args.manifest)
    (args.out/'verified.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


def infer(args):
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from env.navsim.v2a_data import NavtrainV2ADataset
    from env.navsim.visual_config import validate_visual_checkpoint
    from env.navsim.device_guard import initialize_guard
    from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
    t0 = time.perf_counter()
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    local = int(os.getenv('LOCAL_RANK', '0'))
    proof = initialize_guard()
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    records = json.loads(args.manifest.read_text())['records']
    if args.limit:
        records = records[:args.limit]
    ds = NavtrainV2ADataset(args.index, os.environ['OPENSCENE_DATA_ROOT'], 'val', args.cache,
                           include_aux=False, load_depth=True)
    assert all(ds.tokens[r['index']] == r['token'] for r in records)
    indices = list(range(rank, len(records), world))
    data_indices = [records[i]['index'] for i in indices]
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=data_indices, num_workers=args.workers,
                    pin_memory=True, **({'prefetch_factor':2} if args.workers else {}))
    args.out.mkdir(parents=True, exist_ok=True)
    models, identity = {}, {}
    for name, path in [('base', args.base_checkpoint), ('depth', args.depth_checkpoint)]:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        _, visual_hash = validate_visual_checkpoint(ck)
        state = ck['ema']
        model = NavsimPlannerV2A(ck['config']['visual_config'], state['planner_head.anchors_64_disp'],
                                auxiliary=False, scoring_mode='expected_pdms', num_quality=6)
        model.load_state_dict(state, strict=True)
        models[name] = model.to(device).eval()
        identity[name] = dict(checkpoint=str(path), sha256=digest(path), visual_sha256=visual_hash,
                              epoch=ck.get('epoch'), step=ck.get('step'), config=ck['config'])
    buffers = {name:[] for name in models}
    bins = torch.arange(118, device=device).float()*.5+1.25
    offset = 0
    with torch.inference_mode():
        for xb, yb in dl:
            x = {k:v.to(device) for k,v in xb.items()}
            gt = yb['gt_depth'].to(device)
            mask = gt > 0
            bsz = len(gt)
            for name, model in models.items():
                out = model(x, return_details=True)
                layer = out['layers'][-1]
                yaw = torch.atan2(layer['heading'][...,0], layer['heading'][...,1])
                poses = torch.cat([layer['traj'], yaw[...,None]], -1)
                probs = out['depth']
                if probs.shape != (bsz,8,118,16,44):
                    raise ValueError(probs.shape)
                mean = (probs*bins[None,None,:,None,None]).sum(2)
                mode = bins[probs.argmax(2)]
                stats = []
                for i in range(bsz):
                    g = gt[i][mask[i]].double()
                    p = mean[i][mask[i]].double()
                    m = mode[i][mask[i]].double()
                    if len(g)==0:
                        raise ValueError('No valid depth blocks')
                    err = p-g
                    entropy = -(probs[i].clamp_min(1e-12)*probs[i].clamp_min(1e-12).log()).sum(1)
                    stats.append([len(g), err.abs().sum().item(), err.square().sum().item(),
                                  (err.abs()/g).sum().item(),
                                  (torch.maximum(p/g,g/p)<1.25).double().sum().item(),
                                  (m-g).abs().sum().item(), entropy.mean().item()])
                row = {k:out[k].cpu().numpy() for k in ['z_safe','z_im','selected','score']}
                row.update(poses64=poses.cpu().numpy(), target=yb['target'].numpy(),
                           ego_status=xb['ego_status'].numpy(), layer_2_disp=layer['disp'].cpu().numpy(),
                           depth_stats=np.asarray(stats,dtype=np.float64),
                           idx=np.asarray(indices[offset:offset+bsz],dtype=np.int32))
                if not all(np.isfinite(v).all() for v in row.values()):
                    raise ValueError('Nonfinite validation output')
                buffers[name].append(row)
            offset += bsz
            if offset % 50 < bsz or offset == len(indices):
                print(f'[paired rank{rank}] {offset}/{len(indices)} seconds={time.perf_counter()-t0:.1f}',flush=True)
    for name, rows in buffers.items():
        np.savez(args.out/f'{name}_rank{rank}.npz', **{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    (args.out/f'device_rank{rank}.json').write_text(json.dumps(proof,indent=2)+'\n')
    if world > 1:
        dist.barrier()
    if rank == 0:
        for name in models:
            parts = [np.load(args.out/f'{name}_rank{r}.npz') for r in range(world)]
            ids = np.concatenate([p['idx'] for p in parts]); order=np.argsort(ids)
            assert np.array_equal(ids[order],np.arange(len(records)))
            merged={k:np.concatenate([p[k] for p in parts])[order] for k in parts[0].files if k!='idx'}
            merged.update(tokens=np.array([r['token'] for r in records]),log_names=np.array([r['log'] for r in records]))
            np.savez(args.out/f'val_{name}.npz',**merged)
        summary=dict(samples=len(records), logs=len({r['log'] for r in records}), identity=identity,
                     manifest_sha256=digest(args.manifest), source_sha256=digest(__file__),
                     seconds=time.perf_counter()-t0, physical_device_proof=proof)
        (args.out/'verified.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(dict(samples=len(records),seconds=summary['seconds'])),flush=True)
    if world > 1:
        dist.destroy_process_group()


def score(args):
    from navsim.common.dataloader import MetricCacheLoader
    from env.navsim.eval_all64_pdms import _score_token_all64
    table=np.load(args.table); tokens=table['tokens']; poses=table['poses64']
    caches=MetricCacheLoader(args.cache).metric_cache_paths
    assert set(tokens)<=set(caches)
    t0=time.perf_counter()
    metrics=[]
    work=[(str(tok),str(caches[str(tok)]),p) for tok,p in zip(tokens,poses,strict=True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(token,m) in enumerate(pool.map(_score_token_all64,work,chunksize=4)):
            assert token==tokens[i] and np.isfinite(m).all()
            metrics.append(m)
            if (i+1)%100==0 or i+1==len(tokens):
                print(f'[validation official all64] {i+1}/{len(tokens)} seconds={time.perf_counter()-t0:.1f}',flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out,**{k:table[k] for k in table.files},metrics=np.stack(metrics))
    args.out.with_suffix('.json').write_text(json.dumps(dict(samples=len(tokens),table_sha256=digest(args.table),
        manifest_source='navtrain-val only',seconds=time.perf_counter()-t0),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--index',type=Path,required=True);a.add_argument('--per-log',type=int,default=5);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('cache');a.add_argument('--manifest',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--workers',type=int,default=8);a.add_argument('--limit',type=int,default=0)
    a=sub.add_parser('infer')
    for name in ['manifest','index','cache','base-checkpoint','depth-checkpoint','out']:a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--workers',type=int,default=2);a.add_argument('--batch-size',type=int,default=2);a.add_argument('--limit',type=int,default=0)
    a=sub.add_parser('score')
    for name in ['table','cache','out']:a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--workers',type=int,default=16)
    args=p.parse_args();globals()[args.action](args)


if __name__=='__main__':main()
