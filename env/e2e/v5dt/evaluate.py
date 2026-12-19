"""Frozen val winner. Four inference ablations plus two fixed-pool swaps against V5-D Ep9."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from env.e2e import build_v5d_cache as teacher
from env.e2e.listwise_cache import immutable_json, identity
from env.e2e.v4b_stage2 import EQ, META, write_arrays
from env.e2e.v5b_navtest import metadata
from env.e2e.v5b_val import pack_candidates
from env.e2e.v5d.accept import frozen, get_best as single_lock
from .common import WORK, EVAL, base, build, config, early_stop, read, save, sha
from .data import Windows, assemble, move_inputs
from .device import setup, verify_proofs
from .windows import relative, time_axis

TRAIN = WORK/'train'
HARD = EVAL.parent/'navsim_navhard_two_stage'
V2 = Path('work_dirs/navsim/epdms_navtest/metric_cache')
FLAGS = dict(full=(True, True, True), off=(False, False, False), glob=(True, False, False),
             rays=(True, True, False))
METHODS = [*FLAGS, 'single', 'single_to_full', 'full_to_single']


def lock():
    from .release import release, require_gate, success
    require_gate()
    success('train')
    bound = release(True)
    assert bound == read(TRAIN/'release.json')
    final = read(TRAIN/'completed.json')
    curve = final['curve']
    assert curve == read(TRAIN/'curve.json') and 1 <= len(curve) <= 12
    assert final['validation_sha256'] == sha(Path(__file__).with_name('val.py'))
    for i, row in enumerate(curve, 1):
        folder = TRAIN/f'val/epoch_{i}'
        assert row == dict(epoch=i, step=2660*i, **read(folder/'metrics.json'))
        assert row['slices']['all']['n'] == 18179 and sha(folder/'scores.npz') == row['scores_sha256']
        assert [sha(folder/f'rank_{r}.npz') for r in range(4)] == row['candidates_sha256']
        with np.load(folder/'scores.npz') as data:
            assert data['metrics'].shape == (18179, 7)
            np.testing.assert_allclose(data['metrics'][:, -1].mean(), row['val_score'], atol=1e-12, rtol=0)
        assert not early_stop(curve[:i-1])
    if early_stop(curve):
        assert final['reason'] == 'two_val_drops'
        assert read(TRAIN/'early_stop.json')['scores'] == [r['val_score'] for r in curve[-3:]]
    else:
        assert final['reason'] == 'epoch_limit' and len(curve) == 12
    steps = 0
    for steps, line in enumerate((TRAIN/'iterations.jsonl').open(), 1):
        row = json.loads(line)
        assert row['step'] == steps and row['finite'] and row['epoch'] == (steps-1)//2660+1
    assert steps == 2660*len(curve)
    assert sha(TRAIN/'last.ckpt') == final['last_sha256']
    best = max(curve, key=lambda e:e['val_score'])
    assert final['best'] == best and final['sha256'] == sha(TRAIN/'best.ckpt')
    last = torch.load(TRAIN/'last.ckpt', weights_only=False, map_location='cpu')
    assert last['curve'] == curve and last['best_sha256'] == final['sha256'] and last['release'] == bound
    original = single_lock()
    assert original['epoch'] == 9
    immutable_json(EVAL/'best.json', dict(epoch=best['epoch'], score=best['val_score'], checkpoint=final['sha256'],
                   completion=sha(TRAIN/'completed.json'), single=original,
                   sources={str(p):sha(p) for p in (Path('env/e2e/v5dt')/name for name in
                            ['evaluate.py','analysis.py','eval.sh'])}))


def binding():
    info = read(EVAL/'best.json')
    assert info['checkpoint'] == sha(TRAIN/'best.ckpt') and info['single'] == single_lock()
    assert info['completion'] == sha(TRAIN/'completed.json')
    assert all(sha(path) == digest for path, digest in info['sources'].items())
    return info


def navtest_frames(meta, indices):
    hashes = read(V2/'identity.json')['raw']
    result = {}
    for log in sorted(set(meta['log_names'][indices])):
        path = Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/test'/(log+'.pkl')
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[log]
        frames = pickle.loads(raw)
        wanted = {meta['tokens'][i]:i for i in indices[meta['log_names'][indices] == log]}
        for j, frame in enumerate(frames):
            if frame['token'] not in wanted:
                continue
            i = wanted[frame['token']]
            assert j >= 3 and i not in result
            EQ(np.asarray(frame['ego_dynamic_state'][:2], 'f'), meta['velocity'][i])
            window = frames[j-3:j+1]
            for f in window:
                teacher.old.check_raw(f)
                assert f['log_name'] == log
            result[i] = window
    assert len(result) == len(indices)
    return result


def hard_inputs(mode):
    sys.path.insert(0, str(HARD.resolve()))
    import protocol as p
    from env.e2e.v4b_hard import PROTOCOL, SCORER
    assert p.ROOT == HARD.resolve() and mode in ('smoke', 'full')
    assert sha(HARD/'protocol.py') == PROTOCOL and sha(HARD/'score.py') == SCORER
    plan = p.read_plan()
    assert p.read(p.CACHE/'completed.json')['plan'] == plan['binding'] == read(HARD/'full/v4/passed.json')['binding']
    assert identity(plan['records']) == plan['source']['records_sha256']
    tokens = p.flatten(plan['smoke'])
    if mode == 'full':
        for name in FLAGS:
            ref = read(EVAL/'navhard/smoke'/name/'passed.json')
            assert ref['passed'] and ref['valid'] == 32 and ref['binding'] == plan['binding']
        first = set(tokens)
        tokens += [t for t in p.flatten(plan['groups']) if t not in first]
    assert len(tokens) == len(set(tokens)) == (32 if mode == 'smoke' else 5912)
    return p, plan, np.array(tokens)


def hard_rig(scenes, plan, token):
    from env.navsim.data import CAMERAS
    agent = scenes.get_agent_input_from_token(str(token))
    rec = plan['records'][token]
    assert len(agent.cameras) == len(agent.ego_statuses) == 4
    current = agent.ego_statuses[-1]
    status = np.concatenate((current.ego_velocity, current.ego_acceleration)).astype('f')
    cmd = np.asarray(current.driving_command, 'f')
    EQ(status, rec['ego'])
    EQ(cmd, rec['command'])
    row = dict(scope=('navhard', rec['log'], token), keys=list(range(4)), age=time_axis(rec['history_times']),
               poses=[s.ego_pose for s in agent.ego_statuses], ego_status=status, command=cmd)
    def rigs():
        for rig in agent.cameras:
            rgb, ks, poses = [], [], []
            for name in CAMERAS:
                cam = getattr(rig, name)
                k = np.asarray(cam.intrinsics, np.float64)
                maps = teacher.old.rectify(tuple(k.ravel()), tuple(np.ravel(cam.distortion)))
                assert cam.image.shape == (1080, 1920, 3)
                rgb.append(cv2.remap(cam.image, *maps, cv2.INTER_LINEAR))
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = cam.sensor2lidar_rotation, cam.sensor2lidar_translation
                poses.append(pose)
                ks.append(k)
            yield rgb, np.stack(ks), np.stack(poses)
    return row, rigs()


def online_batch(ids, extractor, windows=None, hard=None):
    rows, items = [], {}
    blobs = Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test'
    for i in ids:
        if hard is None:
            frames = windows[i]
            f = frames[-1]
            row = dict(scope=('navtest', f['log_name']), keys=[h['token'] for h in frames],
                       age=time_axis([int(h['timestamp']) for h in frames]), poses=relative(frames),
                       ego_status=f['ego_dynamic_state'], command=f['driving_command'])
            for k, frame in zip(row['keys'], frames, strict=True):
                items[row['scope'], k] = frame
        else:
            scenes, plan, tokens = hard
            row, rigs = hard_rig(scenes, plan, tokens[i])
            for j, data in enumerate(extractor(list(rigs))):
                items[row['scope'], j] = data
        rows.append(row)
    if hard is None:
        items = dict(zip(items, teacher.extract_frames(extractor, blobs, items.values()), strict=True))
    return assemble(rows, lambda key:(items.pop(key), 0))[0]


def inference(net, single, x):
    from directe2e_heads.temporal_v5d import FIELDS
    ego, cmd = x['ego_status'], x['command']
    results, worlds, states = {}, {}, {}
    for name in [*FLAGS, 'single']:
        if name == 'single':
            model = single
            world = single.encoder(**{k:x[k] for k in FIELDS}, rope=single.rope)
        else:
            model = net
            model.switch(*FLAGS[name])
            world = net.build_world(x)
        _, layers = model.planner(world, ego, model.z0, model.bike, model.rope, model.probe)
        state = layers[-1]
        if name in ('full', 'single'):
            worlds[name], states[name] = world, state
        score = model.score(world, state, ego, cmd)
        check = model.bike(state['z'], ego[:, 0])
        for key in ('traj_8', 'traj_40'):
            assert torch.equal(check[key], state[key])
        results[name] = (state, score)
    net.switch(*FLAGS['full'])
    for src, dst, model in [('single','full',net), ('full','single',single)]:
        results[src+'_to_'+dst] = states[src], model.score(worlds[dst], states[src], ego, cmd)
    batch = {}
    for name, (state, score) in results.items():
        for k in ('z_safe', 'z_im', 'score', 'selected'):
            batch[name+'_'+k] = score[k]
        if name in ('full', 'single'):
            for k in ('traj_40', 'z'):
                batch[name+'_'+k] = state[k]
        batch[name+'_poses'] = state['traj_8'][torch.arange(len(ego), device=ego.device), score['selected']]
        if name in ('full', 'single'):
            batch[name+'_candidates'] = state['traj_8']
    return {k:v.cpu().numpy() for k,v in batch.items()}


@torch.no_grad()
def export(mode):
    import timm
    cv2.setNumThreads(1)
    device, proof = setup()
    rank = device.index
    info, cfg = binding(), config()
    net = frozen(TRAIN/'best.ckpt', info, cfg, build, device)
    single = frozen(base.WORK/'train/best.ckpt', info['single'], base.config(), base.build, device)
    if mode == 'navtest':
        ds = Windows('val')
        batch, ids, _ = ds.batch(list(range(rank, 32, 8)))
        result = pack_candidates(net(**move_inputs(batch, device)))
        with np.load(TRAIN/f"val/epoch_{info['epoch']}/rank_{rank%4}.npz") as ref:
            EQ(ids.numpy(), ref['index'][rank//4:8:2])
            for k, v in result.items():
                EQ(ref[k][rank//4:8:2], v)
        meta = metadata(SimpleNamespace(meta=META), cfg)
        tokens = meta['tokens']
        windows = navtest_frames(meta, np.arange(rank, len(tokens), 8))
        hard, out = None, EVAL/'navtest'
    else:
        p, plan, tokens = hard_inputs(mode)
        hard = p.load_scenes(plan, True), plan, tokens
        windows, out = None, EVAL/'navhard'/mode
    extractor = teacher.FrozenDualTeacherExtractor(cfg['teachers'], device)
    ids = np.arange(rank, len(tokens), 8)
    parts = []
    for start in range(0, len(ids), 8):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        x = online_batch(ids[start:start+8], extractor, windows, hard)
        base.precision()
        parts.append(inference(net, single, move_inputs(x, device)))
        if start % 128 == 0:
            print(mode, rank, start, len(ids))
    out.mkdir(exist_ok=True, parents=True)
    path = out/f'rank_{rank}.npz'
    proof['peak_gib'] = torch.cuda.max_memory_allocated()/2**30
    sums = write_arrays(path, index=ids, tokens=tokens[ids],
                        **{k:np.concatenate([part[k] for part in parts]) for k in parts[0]})
    assert binding() == info
    immutable_json(path.with_suffix('.json'), dict(lock=info, device=proof, sha256=sums))


def merge(root, tokens):
    info = binding()
    proofs, parts = [], []
    for rank in range(8):
        path = root/f'rank_{rank}.npz'
        proof = read(path.with_suffix('.json'))
        assert proof['lock'] == info and proof['sha256'] == sha(path)
        proofs.append(proof['device'])
        with np.load(path) as f:
            EQ(f['index'], np.arange(rank, len(tokens), 8))
            parts.append(dict(f))
    assert verify_proofs(proofs)
    order = np.argsort(np.concatenate([p['index'] for p in parts]))
    results = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    EQ(results['tokens'], tokens)
    assert all(np.isfinite(v).all() for v in results.values() if v.dtype.kind == 'f')
    for name in METHODS:
        EQ(results[name+'_selected'], results[name+'_score'].argmax(1))
    return results


def hard_score(mode):
    import pandas as pd
    p, plan, tokens = hard_inputs(mode)
    import score
    assert Path(score.__file__).resolve() == (HARD/'score.py').resolve()
    root = EVAL/'navhard'/mode
    data = merge(root, tokens)
    groups = plan['smoke' if mode == 'smoke' else 'groups']
    summary = {}
    for name in FLAGS:
        folder = root/name
        folder.mkdir(exist_ok=True)
        poses, selected = data[name+'_poses'], data[name+'_selected']
        if mode == 'full':
            with np.load(root.parent/'smoke'/name/'predictions.npz') as ref:
                for k, arr in [('tokens',tokens), ('selected',selected), ('poses',poses)]:
                    EQ(ref[k], arr[:32])
        digest = write_arrays(folder/'predictions.npz', tokens=tokens, selected=selected, poses=poses)
        immutable_json(folder/'inference_verified.json', dict(sha256=digest, checkpoint=binding()['checkpoint'],
                       plan=plan['binding'], frames=len(tokens), source=sha(__file__)))
        score.scope = lambda *_: (groups, folder.resolve())
        score.predictions = lambda *_: (dict(zip(tokens.tolist(), poses)), digest)
        globals()['Replay'] = score.Replay
        score.main(SimpleNamespace(model='v5dt_'+name, mode=mode, workers=24))
        passed = read(folder/'passed.json')
        assert passed['valid'] == len(tokens)
        df = pd.read_csv(folder/'tokens.csv')
        children = df.loc[df.stage == 2]
        assert len(children) == len(tokens)-2*len(groups)
        summary[name] = dict(official=passed['scores'], stage2_equal=children[p.SHORT].mean().to_dict(),
                             children=len(children))
    save(root/'summary.json', summary)


if __name__ == '__main__':
    assert __debug__
    action, mode = sys.argv[1:]
    if action == 'lock':
        lock()
    elif action == 'export':
        export(mode)
    elif action == 'score' and mode == 'navtest':
        from .analysis import navtest
        navtest()
    elif action == 'score':
        hard_score(mode)
    else:
        raise ValueError(action)
