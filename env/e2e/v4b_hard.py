"""Frozen Ep7 dual selection, using V4's verified NAVSIM two-stage cache and scorer."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HARD = Path('eval_results/e2e/navsim_navhard_two_stage').resolve()
sys.path.insert(0, str(HARD))
import protocol as p
from env.e2e.v4b_stage2 import (CFG, TRAIN, ROOT, EQ, METHODS, frozen_selection,
                                 calibrated_choice, verify_choices, write_arrays)

BASE = ROOT/'navhard'
PROTOCOL = '653435c835ba515d1eaedb18ecb9202f10d074af756880830af73a9385f26037'
SCORER = 'd15367e295b8fd66bef469b983cd4d09118677f50b7d251fa6a0e726dca58071'


def inputs(mode):
    assert mode in ('smoke', 'full') and p.ROOT == HARD
    assert p.digest(HARD/'protocol.py') == PROTOCOL and p.digest(HARD/'score.py') == SCORER
    plan = p.read_plan()
    assert p.read(p.CACHE/'completed.json')['plan'] == plan['binding'] == p.read(HARD/'full/v4/passed.json')['binding']
    assert p.identity(plan['records']) == plan['source']['records_sha256']
    lock = frozen_selection()
    assert lock['best']['epoch'] == 7
    assert p.digest(ROOT/'calibration.json') == p.read(ROOT/'navtest/frozen.json')['calibration']
    first = p.flatten(plan['smoke'])
    tokens = first.copy()
    if mode == 'full':
        for method in METHODS:
            done = p.read(BASE/'smoke'/method/'passed.json')
            assert done['passed'] and done['binding'] == plan['binding'] and done['valid'] == 32
        tokens += [t for t in p.flatten(plan['groups']) if t not in set(first)]
    assert len(set(tokens)) == len(tokens) == (32 if mode == 'smoke' else 5912)
    return plan, lock, np.array(tokens)


def export(mode):
    sys.path.insert(0, str(Path(os.environ['V'])/'native'))
    import torch
    from torch.utils.data import DataLoader
    from env.e2e.v3_test_export import Inputs
    from env.e2e.v4b_runtime import setup_5090, build_v4b
    torch.set_grad_enabled(False)
    device, proof = setup_5090()
    rank = device.index
    assert proof == p.read(TRAIN/f'device_rank{rank}.json') and proof['world_size'] == 8
    plan, lock, tokens = inputs(mode)
    ck = torch.load(TRAIN/'best.pth', map_location='cpu', weights_only=False)
    assert ck['config'] == CFG and ck['epoch'] == 7 and ck['step'] == ck['ema_updates'] == 18620
    model = build_v4b(CFG)
    model.load_state_dict(ck['ema'], strict=True)
    del ck
    model.to(device).eval().requires_grad_(False)
    scenes = p.load_scenes(plan, True)
    loader = DataLoader(Inputs(scenes, tokens), batch_size=4, sampler=range(rank, len(tokens), 8),
                        num_workers=4 if mode == 'full' else 0, pin_memory=True)
    batches = []
    for i, (ids, x) in enumerate(loader):
        ts = tokens[ids.numpy()]
        for key, field in [('ego_status', 'ego'), ('command', 'command')]:
            EQ(x[key].numpy(), [plan['records'][t][field] for t in ts])
        assert all(torch.isfinite(v).all() for v in x.values())
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=CFG['amp']):
            pred = model({k: v.to(device) for k, v in x.items()}, return_details=True)
        c = {k: pred[k].cpu().numpy() for k in ('road_m_hat', 'road_M_hat', 'z_safe', 'z_im',
                                                'progress', 'jerk_norm', 'score', 'selected')}
        c.update(index=ids.numpy(), tokens=ts, poses=pred['layers'][-1]['traj_8'].cpu().numpy())
        EQ(c['poses'][np.arange(len(ts)), c['selected']], pred['poses'].cpu().numpy())
        batches.append(c)
        if i % 32 == 0:
            print(rank, i, len(loader), flush=True)
    folder = BASE/mode
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'rank_{rank}.npz'
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    sha = write_arrays(path, **data)
    p.atomic_json(path.with_suffix('.json'), dict(proof=proof, sha256=sha, plan=plan['binding'],
                  source=p.digest(__file__), checkpoint=lock['best']['checkpoint_sha256']))


def freeze(mode):
    plan, lock, tokens = inputs(mode)
    folder = BASE/mode
    parts = []
    for rank in range(8):
        path = folder/f'rank_{rank}.npz'
        meta = p.read(path.with_suffix('.json'))
        assert meta['proof'] == p.read(TRAIN/f'device_rank{rank}.json')
        assert meta['source'] == p.digest(__file__) and meta['sha256'] == p.digest(path)
        assert meta['plan'] == plan['binding'] and meta['checkpoint'] == lock['best']['checkpoint_sha256']
        with np.load(path) as data:
            EQ(data['index'], np.arange(rank, len(tokens), 8))
            parts.append(dict(data))
    order = np.concatenate([r['index'] for r in parts]).argsort()
    c = {k: np.concatenate([r[k] for r in parts])[order] for k in parts[0]}
    flips = verify_choices(c, tokens)
    for method in METHODS:
        root = folder/method
        root.mkdir(exist_ok=True)
        sel = calibrated_choice(c, lock[method])
        poses = c['poses'][np.arange(len(tokens)), sel]
        assert poses.shape == (len(tokens), 8, 3) and poses.dtype == np.float32
        if mode == 'full':
            with np.load(BASE/'smoke'/method/'predictions.npz') as f:
                EQ(f['tokens'], tokens[:32])
                EQ(f['selected'], sel[:32])
                EQ(f['poses'], poses[:32])
        sha = write_arrays(root/'predictions.npz', tokens=tokens, selected=sel, poses=poses)
        p.immutable_json(root/'inference_verified.json', dict(sha256=sha, plan=plan['binding'],
            checkpoint=meta['checkpoint'], source=meta['source'], frames=len(sel), fp64_ties=flips,
            params=lock[method], changed=int((sel != c['selected']).sum())))
        print('Frozen', mode, method, sha)


def score_mode(mode, method, workers):
    import score
    assert method in METHODS and Path(score.__file__).resolve() == HARD/'score.py'
    plan, lock, tokens = inputs(mode)
    root = BASE/mode/method
    groups = plan['smoke' if mode == 'smoke' else 'groups']
    info = p.read(root/'inference_verified.json')
    assert info['checkpoint'] == lock['best']['checkpoint_sha256'] and info['params'] == lock[method]
    assert info['plan'] == plan['binding'] and info['sha256'] == p.digest(root/'predictions.npz')
    with np.load(root/'predictions.npz') as f:
        EQ(f['tokens'], tokens)
        pred = dict(zip(tokens.tolist(), f['poses']))
    # Substitute only the input registry and frozen predictions. Use V4's simulation and aggregation.
    score.scope = lambda *_: (groups, root)
    score.predictions = lambda *_: (pred, info['sha256'])
    globals()['Replay'] = score.Replay
    score.main(SimpleNamespace(model='v4b_'+method, mode=mode, workers=int(workers)))


if __name__ == '__main__':
    {'export': export, 'freeze': freeze, 'score': score_mode}[sys.argv[1]](*sys.argv[2:])
