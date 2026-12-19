"""Unattended, validation-locked V5-D acceptance and frozen-pool scorer swap."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import cv2
import numpy as np
import torch

from env.e2e.listwise_cache import digest, immutable_json, read
from env.e2e.v4b_stage2 import EQ, META, NAMES, evaluate, metrics_summary, write_arrays
from env.e2e.v5b_navtest import frames, metadata
from env.e2e.v5b_val import pack_candidates
from env.e2e.v5d_common import (WORK, CACHE, EVAL, config, build, move, setup, check_outputs, precision,
                                verify_device_nodes, verify_proofs)
from env.e2e import build_v5d_cache as teacher_d
from env.e2e import build_v5b_cache as teacher_c

TRAIN = WORK/'train'
BEST = TRAIN/'best.ckpt'
HARD = EVAL.parent/'navsim_navhard_two_stage'
TEST = EVAL/'navtest'
C_TEST = EVAL.parent/'navsim_v5c_scratch/navtest'
C_BEST = WORK.parent/'navsim_v5c_scratch/train/best.ckpt'
V2 = Path('work_dirs/navsim/epdms_navtest/metric_cache')
V1 = Path('work_dirs/navsim/metric_cache/navtest')
METHOD = 'v5d_best'


def lock_best():
    from env.e2e.v5c_navtest import checkpoint
    from env.e2e.v5d.finish import REQUEST, inspect_stop, verify_release
    cfg = config()
    verify_release()
    result = read(TRAIN/'completed.json')
    if result.get('reason') == 'user_early_stop':
        if result != inspect_stop(read(REQUEST), cfg):
            raise ValueError('Unverified early stop')
    else:
        result = checkpoint(SimpleNamespace(ckpt=BEST), cfg)
    lock = dict(checkpoint=result['sha256'], epoch=result['best']['epoch'], score=result['best']['val_score'],
                release=digest(TRAIN/'release.json'), source=digest(__file__),
                completion=digest(TRAIN/'completed.json'))
    immutable_json(EVAL/'best.json', lock)
    print('Locked best EMA', lock)


def get_best():
    lock = read(EVAL/'best.json')
    assert lock['completion'] == digest(TRAIN/'completed.json')
    result = read(TRAIN/'completed.json')
    if result['reason'] == 'user_early_stop':
        from env.e2e.v5d.finish import REQUEST, check_stop
        check_stop(read(REQUEST), result['curve'], config()['epochs'])
        assert read(REQUEST) == result['stop']
    else:
        assert result['reason'] == 'epoch_limit' and len(result['curve']) == config()['epochs']
    assert lock['source'] == digest(__file__) and digest(BEST) == lock['checkpoint']
    assert lock['release'] == digest(TRAIN/'release.json')
    return lock


def hard_inputs(mode):
    sys.path.insert(0, str(HARD.resolve()))
    import protocol as p
    from env.e2e.v4b_hard import PROTOCOL, SCORER
    assert p.ROOT == HARD.resolve() and mode in ('smoke', 'full')
    assert digest(HARD/'protocol.py') == PROTOCOL and digest(HARD/'score.py') == SCORER
    plan = p.read_plan()
    assert p.read(p.CACHE/'completed.json')['plan'] == plan['binding'] == read(HARD/'full/v4/passed.json')['binding']
    assert p.identity(plan['records']) == plan['source']['records_sha256']
    tokens = p.flatten(plan['smoke'])
    if mode == 'full':
        smoke = read(EVAL/'navhard/smoke/passed.json')
        assert smoke['passed'] and smoke['valid'] == 32 and smoke['binding'] == plan['binding']
        first = set(tokens)
        tokens += [t for t in p.flatten(plan['groups']) if t not in first]
    assert len(tokens) == len(set(tokens)) == (32 if mode == 'smoke' else 5912)
    return p, plan, np.array(tokens)


def hard_rig(scenes, plan, token):
    from env.navsim.data import CAMERAS
    agent = scenes.get_agent_input_from_token(str(token))
    rig, ego = agent.cameras[-1], agent.ego_statuses[-1]
    rgb, ks, poses = [], [], []
    for name in CAMERAS:
        cam = getattr(rig, name)
        k = np.asarray(cam.intrinsics, np.float64)
        maps = teacher_c.rectify(tuple(k.ravel()), tuple(np.ravel(cam.distortion)))
        assert cam.image.shape == (1080, 1920, 3)
        rgb.append(cv2.remap(cam.image, *maps, cv2.INTER_LINEAR))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cam.sensor2lidar_rotation, cam.sensor2lidar_translation
        poses.append(pose)
        ks.append(k)
    status = np.concatenate([ego.ego_velocity, ego.ego_acceleration]).astype('f')
    command = np.asarray(ego.driving_command, 'f')
    EQ(status, plan['records'][token]['ego'])
    EQ(command, plan['records'][token]['command'])
    return (rgb, np.stack(ks), np.stack(poses)), dict(ego_status=status, command=command)


def frozen(ckpt, lock, cfg, fn, device):
    state = torch.load(ckpt, weights_only=False, map_location='cpu')
    assert state['config'] == cfg and state['epoch'] == lock['epoch'] and state['step'] == lock['epoch']*2660
    assert state['val_score'] == lock['score']
    net = fn(cfg)
    assert torch.equal(net.z0, state['ema']['z0'])
    net.load_state_dict(state['ema'], strict=True)
    return net.to(device).eval().requires_grad_(False)


def replay(net, rank, device, lock):
    from env.e2e.v5d_train import PackedDataset
    ds = PackedDataset(config(), 'val')
    ids = list(range(rank, 32, 4))
    batch, indices = torch.utils.data.default_collate([ds[i] for i in ids])
    result = pack_candidates(net(**move(batch, device)))
    with np.load(TRAIN/f"val/epoch_{lock['epoch']}/rank_{rank}.npz") as ref:
        EQ(indices.numpy(), ref['index'][:8])
        EQ([ds.records[i]['token'] for i in ids], ref['tokens'][:8])
        for k, v in result.items():
            EQ(ref[k][:8], v)


def input_stream(module, teacher, meta, ids):
    records = frames(meta, V2, ids)
    root = Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test'
    for i, data in zip(ids, module.extract_frames(teacher, root, (records[j] for j in ids)), strict=True):
        row = records[i]
        data.update(ego_status=np.asarray(row['ego_dynamic_state'], 'f'), command=np.asarray(row['driving_command'], 'f'))
        yield data


def hard_stream(teacher, p, plan, tokens):
    scenes = p.load_scenes(plan, True)
    for start in range(0, len(tokens), teacher.batch_size):
        rigs, states = zip(*(hard_rig(scenes, plan, t) for t in tokens[start:start+teacher.batch_size]))
        for data, state in zip(teacher(rigs), states, strict=True):
            yield dict(**data, **state)


def c_model(device):
    from env.e2e import v5c_train, v5c_common
    ref = read(C_TEST/'frozen.json')
    assert digest(C_TEST/'predictions.npz') == ref['predictions_sha256']
    assert digest(C_BEST) == ref['lock']['sha256'] and ref['lock']['epoch'] == 7
    cfg = v5c_common.config()
    return frozen(C_BEST, ref['lock'], cfg, v5c_train.build, device), cfg


def check_part(root, rank, lock):
    path = root/f'rank_{rank}.npz'
    proof = read(path.with_suffix('.json'))
    assert proof['sha256'] == digest(path) and proof['lock'] == lock
    with np.load(path) as data:
        return dict(data), proof['device']


def c_precision():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.backends.mha.set_fastpath_enabled(True)


def d_teacher_precision():
    precision()
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)


def score_swap(net, old, x, cx, pool, archived, subset):
    """Restore V5-C state from its frozen EMA. Reject any change to the archived pool."""
    from directe2e_heads.navsim_v4_planner_head import energy
    c_precision()
    cached = []
    hook = old.scorer.register_forward_pre_hook(lambda module, args: cached.append(args))
    try:
        c = old(**cx)
    finally:
        hook.remove()
    for key, value in pack_candidates(c).items():
        EQ(archived[key][subset], value)
    tokens, _, ego, cmd, sampler, maps = cached[0]
    precision()
    ds = net.bike(pool['controls'], ego[:, 0])
    EQ(ds['traj_8'].cpu().numpy(), pool['candidates'].cpu().numpy())
    c_precision()
    safe, im = old.scorer(tokens, ds['traj_8'], ego, cmd, sampler, maps)
    dc = energy(ds, safe, im, **old.energy_cfg)
    precision()
    world = net.encoder(**{k: x[k] for k in teacher_d.SCHEMA}, rope=net.rope)
    cd = net.score(world, c['layers'][-1], ego, cmd)
    EQ(net.score(world, ds, ego, cmd)['selected'].cpu().numpy(), pool['selected'].cpu().numpy())
    result = {}
    for name, source, choice in [('C_to_D', c['candidates'], cd), ('D_to_C', ds['traj_8'], dc)]:
        sel = choice['selected']
        result[name+'_selected'] = sel
        result[name+'_score'] = choice['score']
        result[name+'_poses'] = source[torch.arange(len(sel), device=sel.device), sel]
    return result


@torch.no_grad()
def export(mode):
    cv2.setNumThreads(1)
    device, proof = setup()
    rank = device.index
    lock, cfg = get_best(), config()
    net = frozen(BEST, lock, cfg, build, device)
    assert teacher_d.cache_identity(cfg) == read(CACHE/'identity.json')
    teacher = teacher_d.FrozenDualTeacherExtractor(cfg['teachers'], device)
    if mode in ('navtest', 'cross'):
        meta = metadata(SimpleNamespace(meta=META), cfg)
        tokens = meta['tokens']
        if mode == 'navtest':
            replay(net, rank, device, lock)
        else:
            assert read(EVAL/'navhard/full/passed.json')['valid'] == 5912
            assert read(TEST/'frozen.json')['predictions_sha256'] == digest(TEST/'predictions.npz')
            c_precision()
            old, c_cfg = c_model(device)
            old_teacher = teacher_c.FrozenDualTeacherExtractor(c_cfg['teachers'], device)
            assert digest(C_TEST/f'rank_{rank}.npz') == read(C_TEST/f'rank_{rank}.json')['sha256']
            with np.load(C_TEST/f'rank_{rank}.npz') as data:
                archived = dict(data)
            pool, _ = check_part(TEST, rank, lock)
            EQ(archived['tokens'], pool['tokens'])
            EQ(archived['index'], pool['index'])
        out = EVAL/mode
    else:
        p, plan, tokens = hard_inputs(mode)
        out = EVAL/'navhard'/mode
    ids = np.arange(rank, len(tokens), 4)
    if mode in ('navtest', 'cross'):
        stream = input_stream(teacher_d, teacher, meta, ids)
        if mode == 'cross':
            c_stream = input_stream(teacher_c, old_teacher, meta, ids)
    else:
        stream = hard_stream(teacher, p, plan, tokens[ids])
    parts = []
    def batch(source, n):
        return move(torch.utils.data.default_collate([next(source) for _ in range(n)]), device)
    for start in range(0, len(ids), 8):
        n = min(8, len(ids)-start)
        d_teacher_precision()
        x = batch(stream, n)
        precision()
        if mode == 'cross':
            c_precision()
            cx = batch(c_stream, n)
            subset = slice(start, start+n)
            selected = move({k: torch.from_numpy(pool[k][subset]) for k in
                             ('controls', 'selected', 'candidates')}, device)
            values = score_swap(net, old, x, cx, selected, archived, subset)
        else:
            pred = net(**x)
            if not check_outputs(pred):
                raise FloatingPointError('Invalid V5-D output')
            values = {k: pred[k] for k in ('poses', 'selected', 'score')}
            # Keep the same replay contract for real and synthetic inputs. Cross scoring stays separate.
            values.update(controls=pred['layers'][-1]['z'], candidates=pred['candidates'],
                          ego=x['ego_status'], traj_20=pred['layers'][-1]['traj_20'],
                          traj_40=pred['layers'][-1]['traj_40'], z_safe=pred['z_safe'], z_im=pred['z_im'],
                          jerk_norm=pred['jerk_norm'], progress=pred['progress'], fixed=pred['fixed'],
                          log_im=pred['log_im'])
        if torch.cuda.max_memory_allocated() >= 85*2**30:
            raise MemoryError('Peak limit exceeded')
        parts.append({k: v.cpu().numpy() for k, v in values.items()})
        if start % 128 == 0:
            print(mode, rank, start+n, len(ids), flush=True)
    assert next(stream, None) is None and (mode != 'cross' or next(c_stream, None) is None)
    assert get_best() == lock
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'rank_{rank}.npz'
    proof.update(nodes=verify_device_nodes(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    sha = write_arrays(path, index=ids, tokens=tokens[ids],
                       **{k: np.concatenate([r[k] for r in parts]) for k in parts[0]})
    immutable_json(path.with_suffix('.json'), dict(device=proof, lock=lock, sha256=sha))


def merge(root, tokens):
    lock = get_best()
    parts, proofs = zip(*(check_part(root, i, lock) for i in range(4)))
    assert verify_proofs(proofs)
    for i, part in enumerate(parts):
        EQ(part['index'], np.arange(i, len(tokens), 4))
    order = np.argsort(np.concatenate([part['index'] for part in parts]))
    result = {k: np.concatenate([part[k] for part in parts])[order] for k in parts[0]}
    EQ(result['tokens'], tokens)
    assert all(np.isfinite(x).all() for x in result.values() if x.dtype.kind == 'f')
    for key in result:
        if key.endswith('selected'):
            EQ(result[key], result[key.replace('selected', 'score')].argmax(1))
    return result


def navtest(mode):
    from navsim.common.dataloader import MetricCacheLoader
    from env.e2e.v4b_stage2 import score_one
    from concurrent.futures import ProcessPoolExecutor
    meta = metadata(SimpleNamespace(meta=META), config())
    tokens, logs = meta['tokens'], meta['log_names']
    paths = MetricCacheLoader(V1).metric_cache_paths
    assert set(paths) == set(tokens)
    assert all(Path(paths[t]).parents[2].name == log for t, log in zip(tokens, logs, strict=True))
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    root = EVAL/mode
    data = merge(root, tokens)
    if mode == 'navtest':
        selected = data['selected'][:, None]
        poses = data['poses'][:, None]
        EQ(poses[:, 0], data['candidates'][np.arange(len(tokens)), selected[:, 0]])
        scores = evaluate(records, dict(tokens=tokens, poses=data['candidates']), selected)
        methods = [METHOD]
    else:
        methods = ['C_to_D', 'D_to_C']
        selected = np.stack([data[m+'_selected'] for m in methods], 1)
        poses = np.stack([data[m+'_poses'] for m in methods], 1)
        with ProcessPoolExecutor(max_workers=24) as executor:
            scores = np.stack([np.array(list(executor.map(score_one, zip(records, batch, strict=True),
                                                           chunksize=8))) for batch in poses.swapaxes(0, 1)], 1)
    ade = np.linalg.norm(poses[..., :2]-meta['target'][:, None, :, :2], axis=-1).mean(-1)
    sha = write_arrays(root/'predictions.npz', tokens=tokens, logs=logs, methods=methods, poses=poses, ade=ade,
                       pdms=scores[..., 6], selected=selected, metrics=scores, names=NAMES)
    summary = {method: metrics_summary(scores[:, i]) for i, method in enumerate(methods)}
    immutable_json(root/'frozen.json', dict(methods=methods, lock=get_best(), predictions_sha256=sha,
                   frames=len(tokens), logs=len(set(logs)), v1=summary,
                   c_digest=digest(C_TEST/'predictions.npz') if mode == 'cross' else None))
    print(summary)


def hard_score(mode):
    p, plan, tokens = hard_inputs(mode)
    import score
    assert Path(score.__file__).resolve() == (HARD/'score.py').resolve()
    root = EVAL/'navhard'/mode
    data = merge(root, tokens)
    poses, sel = data['poses'], data['selected']
    if mode == 'full':
        with np.load(root.parent/'smoke/predictions.npz') as ref:
            for k in ('tokens', 'selected', 'poses'):
                EQ(ref[k], data[k][:32])
    sha = write_arrays(root/'predictions.npz', tokens=tokens, selected=sel, poses=poses)
    immutable_json(root/'inference_verified.json', dict(sha256=sha, checkpoint=get_best()['checkpoint'],
                   plan=plan['binding'], frames=len(tokens), source=digest(__file__)))
    groups = plan['smoke' if mode == 'smoke' else 'groups']
    score.scope = lambda *_: (groups, root.resolve())
    score.predictions = lambda *_: (dict(zip(tokens.tolist(), poses)), sha)
    globals()['Replay'] = score.Replay
    score.main(SimpleNamespace(model=METHOD, mode=mode, workers=24))
    assert read(root/'passed.json')['valid'] == len(tokens)


if __name__ == '__main__':
    assert __debug__
    action, mode = sys.argv[1:]
    assert mode in ('navtest', 'smoke', 'full', 'cross')
    if action == 'export':
        export(mode)
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        if action == 'lock':
            lock_best()
        elif action == 'score' and mode in ('navtest', 'cross'):
            navtest(mode)
        elif action == 'score':
            hard_score(mode)
        else:
            raise ValueError(action)
