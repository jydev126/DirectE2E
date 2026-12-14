"""Frozen V4 last and val-best EMA exports, shared by NAVSIM v1 and v2 top-1 scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import numpy as np

from env.e2e.listwise_cache import digest, immutable_json, read

N = 12146
DEFAULT = dict(alpha_road=1.5, alpha_col=1.5, alpha_hw=.5, w_im=.1, w_prog=0., w_jerk=.02)


def chosen(cfg, role):
    work, val = Path(cfg['work_dir']), Path(cfg['eval_dir'])
    assert cfg['planner'] == 'V4' and cfg['energy'] == DEFAULT
    assert read(work/'train/completed.json') == dict(epoch=12, updates=31920, ema_updates=31920)
    if role == 'last':
        return cfg['epochs']
    s = read(val/'official_summary.json')
    assert {x['epoch'] for x in s['official']} == set(cfg['official_epochs']) | {s['geometry_best']}
    assert s['best'] == max(s['official'], key=lambda x: x['health']['selected'])
    assert s['best_epoch'] == s['best']['epoch']
    return s['best_epoch']


def identity(a, cfg, ep):
    work = Path(cfg['work_dir'])
    ckpt = work/f'train/epoch_{ep}.pth'
    rec = read(ckpt.with_suffix('.json'))
    geo = read(Path(cfg['eval_dir'])/f'epoch_{ep}/geometry.json')
    assert rec['epoch'] == ep and rec['step'] == ep * 2660
    assert rec['sha256'] == geo['checkpoint_sha256']
    return dict(epoch=ep, key='ema', checkpoint=str(ckpt), sha256=rec['sha256'],
                config=str(a.config), config_sha256=digest(a.config), energy=cfg['energy'],
                release=digest(work/'gate_b/release.json'), metadata_sha256=digest(a.meta),
                source=digest(__file__), val_predictions=geo['candidates_sha256'])


def forward(model, batch, device):
    pred = model({k: v.to(device, non_blocking=True) for k, v in batch.items()}, return_details=True)
    out = {k: pred[k].cpu().numpy() for k in ('fixed','log_im','score','selected','z_safe','z_im','progress')}
    out['poses64'] = pred['layers'][-1]['traj_8'].cpu().numpy()
    out['ego_status'] = batch['ego_status'].numpy()
    assert all(np.isfinite(x).all() for x in out.values())
    np.testing.assert_array_equal(out['selected'], (out['fixed'] + .1*out['log_im']).argmax(1))
    np.testing.assert_array_equal(out['poses64'][np.arange(len(out['selected'])),out['selected']],
                                  pred['poses'].cpu().numpy())
    return out


def export(a, cfg, ep):
    import torch
    import torch.distributed as dist
    import yaml
    from torch.utils.data import DataLoader
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import SceneLoader
    from env.e2e.v3_test_export import Inputs
    from env.e2e.v4_data import V4Dataset
    from env.e2e.v4_runtime import setup, build
    from env.navsim.data import sensor_config
    from env.navsim.device_guard import verify_device_nodes
    from env.navsim.visual_config import validate_visual_checkpoint

    torch.set_grad_enabled(False)
    device, proof = setup()
    rank = device.index
    assert int(os.environ['WORLD_SIZE']) == 4 and int(os.environ['RANK']) == rank
    dist.init_process_group('nccl')
    root = a.out/f'epoch_{ep}'
    lock = identity(a, cfg, ep)
    work = Path(cfg['work_dir'])
    release = read(work/'gate_b/release.json')
    assert lock['config_sha256'] == release['config_sha256']
    assert digest(a.nuimages) == release['nuimages_sha256']
    assert digest(cfg['control_anchors']) == release['anchor_sha256']
    for name, expected in release['source_sha256'].items():
        assert digest(name) == expected, name
    assert digest(lock['checkpoint']) == lock['sha256']
    ck = torch.load(lock['checkpoint'], map_location='cpu', weights_only=False)
    validate_visual_checkpoint(ck)
    assert ck['config'] == cfg and ck['epoch'] == ep and ck['step'] == ck['ema_updates'] == ep*2660
    assert ck['identity'] == release
    model = build(cfg, a.nuimages)
    model.load_state_dict(ck['ema'], strict=True)
    del ck
    model.to(device).eval()
    val = V4Dataset(cfg, 'val')
    probe = np.arange(rank,32,4)
    x, _ = next(iter(DataLoader(val, batch_size=8, sampler=probe)))
    test = forward(model,x,device)
    ref_path = Path(cfg['eval_dir'])/f'epoch_{ep}/candidates.npz'
    if rank == 0:
        assert digest(ref_path) == lock['val_predictions']
    with np.load(ref_path) as ref:
        np.testing.assert_array_equal(test['selected'], ref['selected'][probe])
        err = float(np.abs(test['poses64'] - ref['poses'][probe]).max())
        assert err < 1e-4, err
    proof.update(val_max_abs=err, deterministic=torch.are_deterministic_algorithms_enabled(),
                 tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32])
    assert proof['deterministic'] and all(proof['tf32'])
    print('preflight',rank,proof,flush=True)
    dist.barrier()
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
        immutable_json(root/'lock.json', lock)
    dist.barrier()
    immutable_json(root/f'device_{rank}.json',proof)
    with np.load(a.meta) as meta:
        tokens, logs = meta['tokens'], meta['log_names']
    split = Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec = yaml.safe_load(split.read_text())
    assert len(tokens)==len(set(tokens))==N and len(set(logs))==136 and set(tokens)==set(spec['tokens'])
    for key in ('_target_','_convert_'):
        spec.pop(key,None)
    for name in ('train','val'):
        rows = read(Path(cfg['manifests'])/(name+'_manifest.json'))['records']
        assert set(tokens).isdisjoint(r['token'] for r in rows) and set(logs).isdisjoint(r['log'] for r in rows)
    data = Path(os.environ['OPENSCENE_DATA_ROOT'])
    scenes = SceneLoader(data/'navsim_logs/test',data/'sensor_blobs/test',SceneFilter(**spec),sensor_config())
    assert set(scenes.tokens)==set(tokens)
    np.testing.assert_array_equal(logs,[scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
    loader = DataLoader(Inputs(scenes,tokens),batch_size=8,sampler=range(rank,N,4),
                        num_workers=5,prefetch_factor=2,pin_memory=True)
    start = time.time()
    parts = []
    for block, (ids,batch) in enumerate(loader):
        result = forward(model,batch,device)
        ids = ids.numpy()
        result.update(index=ids,tokens=tokens[ids],log_names=logs[ids])
        if block%40 == 0:
            print('export',rank,block,len(loader),time.time()-start,flush=True)
        parts.append(result)
    path = root/f'rank_{rank}.npz'
    with path.open('xb') as f:
        np.savez(f,**{k:np.concatenate([r[k] for r in parts]) for k in parts[0]})
    immutable_json(root/f'done_{rank}.json',dict(nodes=verify_device_nodes(),frames=len(loader.sampler),
                    seconds=time.time()-start,sha256=digest(path)))
    dist.barrier()
    dist.destroy_process_group()


def merge(a, cfg, ep):
    root = a.out/f'epoch_{ep}'
    assert read(root/'lock.json') == identity(a,cfg,ep)
    parts = []
    for rank in range(4):
        path = root/f'rank_{rank}.npz'
        done = read(root/f'done_{rank}.json')
        assert done['sha256'] == digest(path)
        assert set(done['nodes']) == {f'/dev/alixpu_ppu{i}' for i in (4,5,6,7)}
        with np.load(path) as data:
            np.testing.assert_array_equal(data['index'],np.arange(rank,N,4))
            parts.append(dict(data))
    order = np.concatenate([p['index'] for p in parts]).argsort()
    def join(key):
        return np.concatenate([p[key] for p in parts])[order]
    tokens, logs, sel = join('tokens'), join('log_names'), join('selected')
    assert len(tokens) == len(set(tokens)) == N and len(set(logs)) == 136
    np.testing.assert_array_equal(sel,join('score').argmax(1))
    np.testing.assert_array_equal(sel,(join('fixed')+.1*join('log_im')).argmax(1))
    poses = join('poses64')[np.arange(N),sel]
    with np.load(a.meta) as m:
        np.testing.assert_array_equal(tokens,m['tokens'])
        np.testing.assert_array_equal(logs,m['log_names'])
        ade = np.linalg.norm(poses[...,:2]-m['target'][...,:2].astype(float),axis=-1).mean(-1)
    assert poses.shape == (N,8,3) and np.isfinite(poses).all() and np.isfinite(ade).all()
    return tokens,logs,sel,poses,ade


def pdms(a,cfg,ep):
    from navsim.common.dataloader import MetricCacheLoader
    from env.e2e.navsim_scorer_experiments import _official_one, FIELDS
    tokens, logs, sel, poses, ade = merge(a,cfg,ep)
    cache = MetricCacheLoader(a.cache).metric_cache_paths
    assert set(cache)==set(tokens)
    jobs = [(str(t),str(cache[t]),p) for t,p in zip(tokens,poses)]
    assert all(Path(f).parent.name==t and Path(f).parents[2].name==l for (t,f,_),l in zip(jobs,logs))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        first = pool.submit(_official_one, jobs[0]).result()
        assert first['token']==tokens[0] and first['valid'] and np.isfinite([first[k] for k in FIELDS]).all()
        print('PDMS preflight passed',flush=True)
        rows = [first,*pool.map(_official_one,jobs[1:],chunksize=8)]
    assert all(r['token']==t and r['valid'] for r,t in zip(rows,tokens,strict=True))
    m = np.array([[r[k] for k in FIELDS] for r in rows],dtype=float)
    assert m.shape == (N,7) and np.isfinite(m).all() and m.min()>=0 and m.max()<=1+1e-12
    expected = m[:,0]*m[:,1]*(5*m[:,2]+5*m[:,3]+2*m[:,4])/12
    np.testing.assert_allclose(expected,m[:,6],atol=1e-12,rtol=0)
    path = a.out/f'epoch_{ep}/pdms.npz'
    with path.open('xb') as f:
        np.savez(f,tokens=tokens,logs=logs,selected=sel,metrics=m,names=FIELDS)
    immutable_json(path.with_suffix('.json'),dict(epoch=ep,frames=N,logs=136,sha256=digest(path),
                   lock=digest(path.parent/'lock.json'),ade=float(ade.mean()),mean=dict(zip(FIELDS,m.mean(0).tolist())),
                   formula_error=float(np.abs(expected-m[:,6]).max()),zero=int((m[:,6]==0).sum())))
    print('PDMS complete',ep,N,flush=True)


def freeze(a,cfg):
    best, last = chosen(cfg,'best'), chosen(cfg,'last')
    summary = read(Path(cfg['eval_dir'])/'official_summary.json')
    specs, choices, predictions, scores, errors = {}, [], [], [], []
    for ep in sorted({best,last}):
        tokens,logs,sel,poses,ade = merge(a,cfg,ep)
        root = a.out/f'epoch_{ep}'
        check = read(root/'pdms.json')
        lock = read(root/'lock.json')
        entry, = [x for x in summary['official'] if x['epoch']==ep]
        assert lock['sha256']==entry['checkpoint_sha256'] and check['lock']==digest(root/'lock.json')
        assert check['sha256']==digest(root/'pdms.npz')
        with np.load(root/'pdms.npz') as data:
            for k,v in [('tokens',tokens),('logs',logs),('selected',sel)]:
                np.testing.assert_array_equal(data[k],v)
            scores.append(data['metrics'][:,6])
        predictions.append(poses)
        errors.append(ade)
        choices.append(sel)
        specs[f'v4_epoch_{ep}']=dict(lock=lock, pdms=check)
    dest = a.out/'predictions.npz'
    with dest.open('xb') as f:
        np.savez(f,tokens=tokens,logs=logs,methods=list(specs),poses=np.stack(predictions,1),
                 ade=np.stack(errors,1),pdms=np.stack(scores,1),selected=np.stack(choices,1))
    immutable_json(a.out/'frozen.json',dict(methods=list(specs),input=specs,best_epoch=best,last_epoch=last,
                   frames=N,logs=136,selection='default val PDMS',predictions_sha256=digest(dest),
                   val_sha256=digest(Path(cfg['eval_dir'])/'official_summary.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['export','pdms','freeze'])
    parser.add_argument('--role',choices=['best','last'])
    for name in ('config','meta','out','nuimages','cache'):
        parser.add_argument('--'+name,type=Path,required=name in ('config','meta','out'))
    parser.add_argument('--workers',type=int,default=24)
    a=parser.parse_args()
    cfg=read(a.config)
    if a.stage!='export':
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if a.stage=='freeze':
        freeze(a,cfg)
    else:
        assert a.role
        ep=chosen(cfg,a.role)
        if a.stage=='export':
            export(a,cfg,ep)
        else:
            pdms(a,cfg,ep)
