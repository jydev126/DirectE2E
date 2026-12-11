"""Stage 1 only: immutable navtrain manifests, frozen export and official labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import gc
import json
import lzma
import os
from pathlib import Path
import pickle
import resource
import sqlite3
import time
import zlib

import numpy as np

from env.e2e.listwise_cache import (METRICS, SCHEMA, atomic_bytes, atomic_json, binding, chunks,
    digest, identity, immutable_json, load_shard, manifest, read, save_shard)


def prepare(a):
    import yaml
    dev = Path(os.environ['NAVSIM_DEVKIT_ROOT'])
    config_root = dev / 'navsim/planning/script/config'
    split_path = config_root / 'common/train_test_split/scene_filter'
    spec = yaml.safe_load((split_path / 'navtrain.yaml').read_text())
    test = yaml.safe_load((split_path / 'navtest.yaml').read_text())
    groups = yaml.safe_load((config_root / 'training/default_train_val_test_log_split.yaml').read_text())
    official_files = [*sorted((dev / 'navsim/planning/metric_caching').glob('*.py')),
                      *sorted((dev / 'navsim/planning/simulation/planner/pdm_planner').rglob('*.py')),
                      dev / 'navsim/common/dataclasses.py', dev / 'navsim/common/dataloader.py',
                      dev / 'navsim/planning/scenario_builder/navsim_scenario.py', dev / 'navsim/evaluate/pdm_score.py',
                      split_path / 'navtrain.yaml', split_path / 'navtest.yaml',
                      config_root / 'training/default_train_val_test_log_split.yaml']
    dataset_id = dict(schema=SCHEMA, index_sha256=digest(a.index),
                      official_files={str(p.resolve()): digest(p) for p in official_files},
                      map_root=str(Path(os.environ['NUPLAN_MAPS_ROOT']).resolve()), map_version='nuplan-maps-v1.0')
    # Bind the read-only map content as well as raw-log content (per log below).
    dataset_id['maps'] = {str(p): digest(p) for p in sorted(Path(os.environ['NUPLAN_MAPS_ROOT']).rglob('*.gpkg'))}
    a.metric_root.mkdir(parents=True, exist_ok=True)
    immutable_json(a.metric_root / 'identity.json', dataset_id)
    files = [a.index, a.config, a.checkpoint, a.reference, a.old_manifest,
             Path('env/e2e/listwise_cache.py'), Path(__file__), Path('env/e2e/audit_navsim_listwise.py'),
             Path('env/navsim/data.py'), Path('env/navsim/visual_config.py'), Path('env/navsim/device_guard.py'),
             Path('env/navsim/eval_all64_pdms.py'), Path('mmdet3d/models/navsim_planner_v2a.py'),
             Path('mmdet3d/models/fbbev/planner_head/navsim_mmp_head.py'),
             Path('mmdet3d/models/fbbev/planner_head/mmp_geometry.py'),
             Path('mmdet3d/models/fbbev/view_transformation/navsim_projection.py'),
             Path('mmdet3d/models/fbbev/view_transformation/fb_mmp_projection.py')]
    ident = dict(files={str(p.resolve()): digest(p) for p in files}, dataset_identity=identity(dataset_id),
                 checkpoint=str(a.checkpoint.resolve()), weights='ema', config=str(a.config.resolve()),
                 index=str(a.index.resolve()), data_root=str(a.data_root.resolve()),
                 metric_root=str(a.metric_root.resolve()), old_metric_root=str(a.old_metric_root.resolve()),
                 reference=str(a.reference.resolve()), old_manifest=str(a.old_manifest.resolve()),
                 metric_names=list(METRICS), stage2=dict(tau_gt=.1, tau_s=.1, sigma_m=.5, subscore_order=list(METRICS[:5])))
    old = read(a.old_manifest)
    old_tokens = {r['token'] for r in old['records']}
    old_paths = {p.parent.name: p for p in a.old_metric_root.glob('*/*/*/metric_cache.pkl')}
    if set(old_paths) != old_tokens:
        raise ValueError('Old cache coverage differs from old validation manifest')
    old_index = {t: dict(path=str(p.resolve()), sha256=digest(p)) for t, p in old_paths.items()}
    ident['old_cache_index_sha256'] = identity(old_index)
    a.out.mkdir(parents=True, exist_ok=True)
    immutable_json(a.out / 'old_metric_index.json', old_index)
    records = dict(train=[], val=[])
    with sqlite3.connect(a.index.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        for token, split, blob in db.execute('SELECT token,split,data FROM scenes ORDER BY rowid'):
            hist, _ = pickle.loads(zlib.decompress(blob))
            log = hist[-1]['cams']['CAM_F0']['data_path'].split('/')[0]
            if log not in groups[split + '_logs'] or log in test['log_names'] or token in test['tokens']:
                raise ValueError('Official split mismatch/leakage')
            p = old_paths[token] if token in old_paths else a.metric_root / log / 'unknown' / token / 'metric_cache.pkl'
            records[split].append(dict(token=token, log=log, split=split, index=len(records[split]),
                                       metric_cache=str(p.resolve()), reused_metric=token in old_paths))
    if (len(records['train']), len(records['val'])) != (85109, 18179):
        raise ValueError('Incomplete index')
    tokens = [r['token'] for rr in records.values() for r in rr]
    if len(set(tokens)) != 103288 or set(tokens) != set(spec['tokens']):
        raise ValueError('Official token mismatch')
    train_logs = {r['log'] for r in records['train']}
    val_logs = {r['log'] for r in records['val']}
    if train_logs & val_logs or len(train_logs) != 978 or len(val_logs) != 214:
        raise ValueError('Log split mismatch')
    for r in old['records']:
        new = records['val'][r['index']]
        if (r['token'], r['log']) != (new['token'], new['log']):
            raise ValueError('Old validation index drift')
    # 64 deterministic logs across the old validation range; no score access.
    logs = sorted({r['log'] for r in old['records']})
    selected_logs = [logs[i] for i in np.linspace(0, len(logs)-1, 64, dtype=int)]
    smoke_tokens = {next(r['token'] for r in old['records'] if r['log'] == log) for log in selected_logs}
    records['smoke'] = [r for r in records['val'] if r['token'] in smoke_tokens]
    for split, rr in records.items():
        immutable_json(a.out / f'{split}_manifest.json', dict(schema=SCHEMA, split=split, records=rr,
                       identity=ident, identity_sha256=identity(ident), shard_size=256))
    summary = dict(samples={s: len(rr) for s, rr in records.items()}, logs=dict(train=978, val=214),
                   missing_metric=102219, existing_readonly_metric=1069, identity_sha256=identity(ident))
    immutable_json(a.out / 'prepared.json', summary)
    print(json.dumps(summary), flush=True)


def require_gate(a, data):
    if data['split'] == 'smoke':
        return
    if a.gate is None:
        raise ValueError('Full work requires a passed 64-token smoke gate')
    gate = read(a.gate)
    if not gate['passed'] or gate['identity_sha256'] != data['identity_sha256']:
        raise ValueError('Missing, failed or stale smoke gate')


def frozen_gate(model, x, out, tf32):
    """A throwaway probe tests optimizer isolation without implementing Stage 2."""
    import torch
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        first = model(x, return_details=True)
        xy = first['layers'][-1]['traj'].clone()
        hdg = first['layers'][-1]['heading'].clone()
        f = first['bev'].mean((2, 3)).detach()
    probe = torch.nn.Linear(256, 1).to(f.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    opt.zero_grad(set_to_none=True)
    probe(f).square().mean().backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in probe.parameters())
    opt.step()
    with torch.no_grad():
        second = model(x, return_details=True)
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), before[k])]
    result = dict(tokens=8, tf32=tf32, parameters_and_buffers_bit_exact=not changed,
                  changed_state=changed, all_frozen_grad_none=all(p.grad is None for p in model.parameters()),
                  all_frozen_eval=all(not m.training for m in model.modules()), probe_grad_nonzero_finite=bool(grad_ok),
                  xy_bit_exact=torch.equal(xy, second['layers'][-1]['traj']),
                  heading_bit_exact=torch.equal(hdg, second['layers'][-1]['heading']),
                  max_xy_diff=float((xy-second['layers'][-1]['traj']).abs().max()),
                  max_heading_vector_diff=float((hdg-second['layers'][-1]['heading']).abs().max()),
                  max_wrapped_yaw_diff=float(torch.atan2(
                      torch.sin(torch.atan2(hdg[..., 0], hdg[..., 1])-torch.atan2(second['layers'][-1]['heading'][..., 0], second['layers'][-1]['heading'][..., 1])),
                      torch.cos(torch.atan2(hdg[..., 0], hdg[..., 1])-torch.atan2(second['layers'][-1]['heading'][..., 0], second['layers'][-1]['heading'][..., 1]))).abs().max()),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  scope='Stage 1 throwaway linear probe; Stage 2 actual-scorer optimizer test still required')
    result['candidate_gate'] = bool((result['xy_bit_exact'] and result['heading_bit_exact']) or
        (not tf32 and result['deterministic_algorithms'] and result['max_xy_diff'] < 1e-5 and result['max_wrapped_yaw_diff'] < 1e-5))
    result['passed'] = all(result[k] for k in ('parameters_and_buffers_bit_exact', 'all_frozen_grad_none',
        'all_frozen_eval', 'probe_grad_nonzero_finite', 'candidate_gate'))
    atomic_json(out, result)
    if not result['passed']:
        raise ValueError(f'Freeze gate failed: {result}')
    del before, first, second, probe, opt


def export(a):
    import torch
    from torch.utils.data import DataLoader, default_collate
    from env.navsim.data import NavtrainDataset
    from env.navsim.visual_config import validate_visual_checkpoint
    from env.navsim.device_guard import initialize_guard, verify_device_nodes
    from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
    start = time.perf_counter()
    data = manifest(a.manifest)
    require_gate(a, data)
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    local = int(os.getenv('LOCAL_RANK', '0'))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    proof = initialize_guard()
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / f'device_rank{rank}.json', proof)
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.backends.cudnn.allow_tf32 = a.tf32
    ident = data['identity']
    ck = torch.load(ident['checkpoint'], map_location='cpu', weights_only=True)
    validate_visual_checkpoint(ck)
    if ck['config'] != read(ident['config']):
        raise ValueError('Checkpoint config drift')
    model = NavsimPlannerV2A(ident['config'], ck['ema']['planner_head.anchors_64_disp'], auxiliary=False,
                            scoring_mode='expected_pdms', num_quality=6)
    model.load_state_dict(ck['ema'], strict=True)
    model.requires_grad_(False).eval().to(local)
    del ck
    split = 'val' if data['split'] == 'smoke' else data['split']
    ds = NavtrainDataset(ident['index'], ident['data_root'], split)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.freeze_gate and rank == 0:
        x, _ = default_collate([ds[r['index']] for r in data['records'][:8]])
        frozen_gate(model, {k: v.to(local) for k, v in x.items()}, a.out / 'freeze_gate.json', a.tf32)
    bind = binding(a.manifest, a.tf32, a.batch_size)
    done, reused = 0, 0
    # Each rank owns whole contiguous 256-token shards; no DDP padding or duplicates.
    for sid, rr in enumerate(chunks(data['records'], data['shard_size'])):
        if sid % world != rank:
            continue
        path = a.out / f'shard_{sid:05d}.npz'
        toks = [r['token'] for r in rr]
        if load_shard(path, bind, toks) is not None:
            reused += len(rr)
            continue
        ds.db = None
        dl = DataLoader(ds, sampler=[r['index'] for r in rr], batch_size=a.batch_size,
                        num_workers=a.workers, pin_memory=True,
                        **({'prefetch_factor': 2} if a.workers else {}))
        bufs = defaultdict(list)
        with torch.no_grad():
            for x, target in dl:
                xb = {k: v.to(local) for k, v in x.items()}
                y = model(xb, return_details=True)
                last = y['layers'][-1]
                yaw = torch.atan2(last['heading'][..., 0], last['heading'][..., 1])
                poses = torch.cat((last['traj'], yaw[..., None]), -1).cpu().numpy()
                gt = target.numpy()
                batch = dict(poses64=poses, target=gt,
                    ade=np.linalg.norm(poses[..., :2]-gt[:, None, :, :2], axis=-1).mean(-1),
                    selected=y['selected'].cpu().numpy(), native_score=y['score'].cpu().numpy(),
                    ego_status=x['ego_status'].numpy(), command=x['command'].numpy())
                for k, v in batch.items():
                    bufs[k].append(v)
        arrays = {k: np.concatenate(v) for k, v in bufs.items()}
        arrays.update(tokens=np.array(toks), log_names=np.array([r['log'] for r in rr]))
        save_shard(path, arrays, bind, seconds=time.perf_counter()-start)
        done += len(rr)
        print(json.dumps(dict(rank=rank, shard=sid, exported=done, reused=reused,
                              seconds=time.perf_counter()-start)), flush=True)
    proof['actual_device_nodes'] = verify_device_nodes()
    atomic_json(a.out / f'rank{rank}_complete.json', dict(rank=rank, world=world, exported=done, reused=reused,
        binding=bind, device=proof, peak_allocated_mib=torch.cuda.max_memory_allocated(local)/2**20,
        seconds=time.perf_counter()-start, all_frozen_grad_none=all(p.grad is None for p in model.parameters())))


def metric_log(job):
    """Official processor unchanged; only its serialization is made atomic in this worker."""
    log, rr, ident, dataset_id, spec = job
    from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.metric_caching.metric_cache import MetricCache
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    t0 = time.perf_counter()
    log_path = Path(ident['data_root']) / 'navsim_logs/trainval' / (log + '.pkl')
    log_sha = digest(log_path)
    cache_id = dict(dataset_identity=identity(dataset_id), raw_log_sha256=log_sha)
    todo, result = [], []
    for r in rr:
        p = Path(r['metric_cache']); meta = p.with_suffix('.json')
        if p.exists() and meta.exists():
            m = read(meta)
            if m['identity'] != cache_id or digest(p) != m['sha256']:
                raise ValueError(f'Metric cache identity/corruption: {p}')
            result.append(dict(token=r['token'], path=str(p), sha256=m['sha256'], bytes=p.stat().st_size))
        else:
            todo.append(r)
    if todo:
        filt = {k: v for k, v in spec.items() if not k.startswith('_')}
        filt.update(log_names=[log], tokens=[r['token'] for r in todo])
        loader = SceneLoader(Path(ident['data_root']) / 'navsim_logs/trainval', None,
                             SceneFilter(**filt), SensorConfig.build_no_sensors())
        if set(loader.tokens) != {r['token'] for r in todo}:
            raise ValueError(f'Metric SceneLoader token mismatch {log}')
        def atomic_dump(self):
            p = Path(self.file_path)
            atomic_bytes(p, lzma.compress(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL), preset=0))
            # Complete file, then identity sidecar. Orphan payload is recomputed on resume.
            atomic_json(p.with_suffix('.json'), dict(identity=cache_id, sha256=digest(p)))
        MetricCache.dump = atomic_dump
        processor = MetricCacheProcessor(ident['metric_root'], force_feature_computation=True)
        for r in todo:
            scene = Scene.from_scene_dict_list(loader.scene_frames_dicts[r['token']], None,
                num_history_frames=filt['num_history_frames'], num_future_frames=filt['num_future_frames'],
                sensor_config=SensorConfig.build_no_sensors())
            scenario = NavSimScenario(scene, map_root=os.environ['NUPLAN_MAPS_ROOT'], map_version='nuplan-maps-v1.0')
            entry = processor.compute_metric_cache(scenario)
            p = Path(entry.file_name)
            if p.resolve() != Path(r['metric_cache']).resolve():
                raise ValueError('Unexpected official metric path')
            with lzma.open(p, 'rb') as f:
                check = pickle.load(f)
            if not check.route_lane_ids or check.ego_state is None:
                raise ValueError('Invalid official cache object')
            result.append(dict(token=r['token'], path=str(p), sha256=digest(p), bytes=p.stat().st_size))
            del scene, scenario, check
            gc.collect()
    return dict(log=log, records=result, generated=len(todo), reused=len(rr)-len(todo),
                raw_log_sha256=log_sha, seconds=time.perf_counter()-t0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def metric(a):
    import yaml
    data = manifest(a.manifest)
    if not a.probe:
        require_gate(a, data)
    elif a.probe > 16:
        raise ValueError('Pre-gate metric probe limited to 16 tokens')
    ident = data['identity']
    dataset_id = read(Path(ident['metric_root']) / 'identity.json')
    if identity(dataset_id) != ident['dataset_identity']:
        raise ValueError('Dataset identity mismatch')
    for p, sha in {**dataset_id['official_files'], **dataset_id['maps']}.items():
        if digest(p) != sha:
            raise ValueError(f'Dataset input drift: {p}')
    records = [r for r in data['records'] if not r['reused_metric']]
    if a.probe:
        # Distinct logs exercise independent map/scene setup, without reading metrics.
        by_log = {}
        for r in records:
            by_log.setdefault(r['log'], r)
        records = list(by_log.values())[:a.probe]
    groups = defaultdict(list)
    for r in records:
        groups[r['log']].append(r)
    spec = yaml.safe_load((Path(os.environ['NAVSIM_DEVKIT_ROOT']) /
        'navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml').read_text())
    start, results = time.perf_counter(), []
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(log, rr, ident, dataset_id, spec) for log, rr in sorted(groups.items())]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(metric_log, job): job[0] for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            atomic_json(a.out / 'logs' / (result['log'] + '.json'), result)
            results.append(result)
            print(json.dumps(dict(logs=len(results), total_logs=len(jobs),
                tokens=sum(len(r['records']) for r in results), seconds=time.perf_counter()-start)), flush=True)
    atomic_json(a.out / 'complete.json', dict(records=sum(len(r['records']) for r in results),
        generated=sum(r['generated'] for r in results), reused=sum(r['reused'] for r in results),
        seconds=time.perf_counter()-start, workers=a.workers, probe=a.probe,
        max_worker_rss_mib=max((r['peak_rss_mib'] for r in results), default=0),
        dataset_identity=identity(dataset_id)))


def score_one(item):
    from env.navsim.eval_all64_pdms import _score_token_all64
    token, path, poses = item
    sha = digest(path)
    tok, metrics = _score_token_all64(item)
    return tok, metrics, sha


def score(a):
    start = time.perf_counter()
    data = manifest(a.manifest)
    require_gate(a, data)
    bind = binding(a.manifest, a.tf32, a.batch_size)
    a.out.mkdir(parents=True, exist_ok=True)
    old = read(a.manifest.parent / 'old_metric_index.json')
    if identity(old) != data['identity']['old_cache_index_sha256']:
        raise ValueError('Old cache index drift')
    count, reused = 0, 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for sid, rr in enumerate(chunks(data['records'], data['shard_size'])):
            toks = [r['token'] for r in rr]
            raw = a.raw / f'shard_{sid:05d}.npz'
            arrays = load_shard(raw, bind, toks)
            if arrays is None:
                raise ValueError(f'Incomplete raw shard {raw}')
            score_bind = dict(**bind, raw_sha256=digest(raw))
            dest = a.out / raw.name
            if load_shard(dest, score_bind, toks, scored=True) is not None:
                reused += len(rr)
                continue
            jobs = [(r['token'], r['metric_cache'], p) for r, p in zip(rr, arrays['poses64'], strict=True)]
            result = list(pool.map(score_one, jobs, chunksize=4))
            if [r[0] for r in result] != toks:
                raise ValueError('Score order mismatch')
            for r, (_, _, sha) in zip(rr, result, strict=True):
                if r['reused_metric'] and sha != old[r['token']]['sha256']:
                    raise ValueError('Read-only old metric cache drift')
                if not r['reused_metric'] and sha != read(Path(r['metric_cache']).with_suffix('.json'))['sha256']:
                    raise ValueError('New metric cache SHA mismatch')
            arrays.update(metrics=np.stack([r[1] for r in result]), metric_names=np.array(METRICS),
                          metric_cache_sha256=np.array([r[2] for r in result]))
            save_shard(dest, arrays, score_bind, scored=True, seconds=time.perf_counter()-start)
            count += len(rr)
            print(json.dumps(dict(scored=count, reused=reused, shard=sid, seconds=time.perf_counter()-start)), flush=True)
    atomic_json(a.out / 'complete.json', dict(scored=count, reused=reused, seconds=time.perf_counter()-start,
        binding=bind, workers=a.workers))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    q = sub.add_parser('prepare')
    for key in ('index', 'config', 'checkpoint', 'reference', 'old-manifest', 'old-metric-root', 'metric-root', 'data-root', 'out'):
        q.add_argument('--' + key, type=Path, required=True)
    for name in ('export', 'metric', 'score'):
        q = sub.add_parser(name)
        q.add_argument('--manifest', type=Path, required=True)
        q.add_argument('--out', type=Path, required=True)
        q.add_argument('--gate', type=Path)
        q.add_argument('--workers', type=int, default=2)
        if name == 'metric':
            q.add_argument('--probe', type=int, default=0)
        else:
            q.add_argument('--batch-size', type=int, default=2)
            q.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=True)
        if name == 'export':
            q.add_argument('--freeze-gate', action='store_true')
        if name == 'score':
            q.add_argument('--raw', type=Path, required=True)
    a = p.parse_args()
    globals()[a.action](a)


if __name__ == '__main__':
    main()
