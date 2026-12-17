"""Reactive CPU replay of the two locked mappings and every newly failed offset pool.

Use navsim_navhard_two_stage/runtime.sh cpu -m env.e2e.v4b_plateau_hard.
Only pre-aggregation rows are shared, keyed by frozen token and candidate index.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
from pathlib import Path
import pickle
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from hydra.utils import instantiate

from env.e2e.listwise_cache import atomic_bytes, atomic_json, digest, identity, immutable_json, read
from env.e2e.v4b_hard import BASE, HARD, inputs, p
from env.e2e.v4b_plateau import (EQ, LOCK, METHODS, OUT, checked_cal, get_lock, guard, select, shards,
                                 write_arrays)
import score
from score import Replay

DEST = OUT/'navhard'
OLD = BASE/'full'
COLUMNS = p.COLS[:8]


def csv(root):
    proof = read(root/'passed.json')
    assert proof['passed'] and proof['valid'] == 5912
    for k, sha in proof['hashes'].items():
        assert digest(root/k) == sha
    return pd.read_csv(root/'tokens.csv', dtype={'token': str}, float_precision='round_trip').set_index('token')


def setup():
    global PLAN, CFG, CACHE_INDEX, C, POS, BINDING
    guard()
    score.cpu_only()
    assert Path(score.__file__).resolve() == HARD/'score.py'
    lock = get_lock()
    PLAN, cal, tokens = inputs('full')
    CFG = p.settings()
    CACHE_INDEX = read(p.CACHE/'index.json')
    assert identity(CACHE_INDEX) == read(p.CACHE/'completed.json')['index']
    assert p.split(CFG) == PLAN['groups'] and PLAN['source']['navsim'] == score.upstream()
    C = shards(OLD, tokens, PLAN['binding'])
    POS = {t: i for i, t in enumerate(tokens)}
    choices = dict(zip(METHODS, select(C, [lock[m] for m in METHODS]).T))
    choices.update(default=C['selected'], calibrated=select(C, [cal['calibrated']])[:, 0])
    v4 = csv(HARD/'full/v4').loc[tokens]
    old = {}
    for m in ('calibrated', 'default'):
        root = OLD/m
        old[m] = csv(root).loc[tokens]
        with np.load(root/'predictions.npz') as d:
            EQ(d['tokens'], tokens)
            EQ(d['selected'], choices[m])
            EQ(d['poses'], C['poses'][np.arange(len(tokens)), choices[m]])
    ref = old['calibrated']
    EQ(v4[['stage', 'lateral_m']].values, ref[['stage', 'lateral_m']].values)
    offset = (ref.stage == 2) & (ref.lateral_m.abs() >= .5)
    added = ref.index[offset & (v4.NC > 0) & (ref.NC == 0)].tolist()
    EQ([offset.sum(), (offset & (v4.NC == 0)).sum(), (offset & (ref.NC == 0)).sum(), len(added)],
       [3633, 377, 394, 39])
    stamp = dict(lock=digest(LOCK), plan=PLAN['binding'], cache=identity(CACHE_INDEX),
                 source=digest(__file__), scorer=digest(HARD/'score.py'),
                 old={m: digest(OLD/m/'passed.json') for m in old}, added=added)
    BINDING = identity(stamp)
    immutable_json(DEST/'binding.json', stamp)
    for name in METHODS:
        root = DEST/'full'/name
        root.mkdir(parents=True, exist_ok=True)
        sel = choices[name]
        sha = write_arrays(root/'predictions.npz', tokens=tokens, selected=sel,
                           poses=C['poses'][np.arange(len(sel)), sel])
        immutable_json(root/'inference_verified.json', dict(sha256=sha, params=lock[name], binding=BINDING,
                       checkpoint=checked_cal()['best']['checkpoint_sha256'],
                       changed_vs_cal=int((sel != choices['calibrated']).sum())))
    return choices, old, added


def smoke(name, choices, workers):
    root = DEST/'smoke'/name
    root.mkdir(parents=True, exist_ok=True)
    sel = choices[name][:32]
    poses = C['poses'][np.arange(32), sel]
    ts = C['tokens'][:32]
    EQ(ts, p.flatten(PLAN['smoke']))
    sha = write_arrays(root/'predictions.npz', tokens=ts, selected=sel, poses=poses)
    immutable_json(root/'inference_verified.json', dict(sha256=sha, binding=BINDING))
    if not (root/'passed.json').exists():
        score.scope = lambda *_: (PLAN['smoke'], root)
        score.predictions = lambda *_: (dict(zip(ts, poses)), sha)
        score.main(SimpleNamespace(model='v4b_'+name, mode='smoke', workers=workers))
    proof = read(root/'passed.json')
    assert proof['valid'] == 32 and proof['checks']['max_difference'] < 1e-11
    for file, checksum in proof['hashes'].items():
        assert digest(root/file) == checksum


def replay(batch):
    score.cpu_only()
    path = DEST/'replays'/(identity(batch)+'.pkl')
    mark = path.with_suffix('.json')
    if mark.exists():
        info = read(mark)
        assert info['binding'] == BINDING and info['sha256'] == digest(path)
        return path
    # One proposal per token per call. Reload the metric cache for every simulation.
    first, second = {}, {}
    for t, k in batch:
        rec = CACHE_INDEX[t]
        assert digest(rec['path']) == rec['sha256'] and rec['stage'] == PLAN['records'][t]['stage']
        target = first if rec['stage'] == 1 else second
        target[t] = score.Trajectory(poses=C['poses'][POS[t], k])
    assert len(first)+len(second) == len(batch)
    rows = score.submission.run_pdm_score(CFG, first, second, instantiate(CFG.simulator),
                                          instantiate(CFG.scorer), p.CACHE)
    df = pd.concat(rows, ignore_index=True).set_index('token').loc[[t for t, k in batch]].reset_index()
    assert df.valid.all() and len(df) == len(batch) and np.isfinite(df[COLUMNS].to_numpy(float)).all()
    for row in df.itertuples():
        meta = PLAN['records'][row.token]
        assert row.log_name == meta['log'] and round(row.start_time*1e6) == meta['time_us']
        assert len(row.ego_simulated_states) == 41 and np.isfinite(row.ego_simulated_states).all()
        EQ(row.weighted_metrics_array, [5,5,2,2,2])
    score.cpu_only()
    atomic_bytes(path, pickle.dumps(df, protocol=5))
    atomic_json(mark, dict(binding=BINDING, batch=batch, sha256=digest(path)))
    return path


def batches(choices, added):
    # Replay all 64 proposals for each added collision, including the original choice as a check.
    rng = np.random.default_rng(0)
    audit = [(t, k) for k in range(64) for t in added]
    fresh = []
    for i, t in enumerate(C['tokens'].tolist()):
        if t in added:
            continue
        have = {choices[m][i] for m in ('calibrated', 'default')}
        for k in sorted({choices[m][i] for m in METHODS} - have):
            fresh.append((t, int(k)))
    print('New predictions', len(fresh), 'audit', len(audit))
    rng.shuffle(fresh)
    jobs = [audit[i:i+5] for i in range(0, len(audit), 5)]
    for i in range(0, len(fresh), 5):
        b = fresh[i:i+5]
        jobs.extend([b] if len(set(t for t,k in b)) == len(b) else [[v] for v in b])
    rng.shuffle(jobs)
    return jobs


def collect(jobs, workers):
    gc.collect()
    gc.freeze()
    started = time.monotonic()
    frames = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        work = {pool.submit(replay, b): b for b in jobs}
        for i, job in enumerate(as_completed(work), 1):
            path = job.result()
            info = read(path.with_suffix('.json'))
            assert info['binding'] == BINDING and digest(path) == info['sha256']
            batch = work[job]
            assert info['batch'] == [list(v) for v in batch]
            df = pd.read_pickle(path)
            EQ(df.token.values, [t for t, k in batch])
            frames.append(df.assign(candidate=[k for t, k in batch]))
            if i % 25 == 0 or i == len(jobs):
                print('reactive batches', i, '/', len(jobs), 'seconds', round(time.monotonic()-started, 1))
    return pd.concat(frames, ignore_index=True)


def prior(name, choices, rows):
    root = OLD/name
    binding = identity(read(root/'score_identity.json'))
    assert binding == read(root/'passed.json')['score_id']
    blocks = []
    for a, b, pairs in PLAN['groups']:
        path = root/'blocks'/(a+'.pkl')
        mark = read(path.with_suffix('.json'))
        assert mark['binding'] == binding and mark['sha256'] == digest(path)
        df = pd.read_pickle(path)
        EQ(df.token.values, mark['tokens'])
        blocks.append(df)
    df = pd.concat(blocks, ignore_index=True).set_index('token').loc[C['tokens']]
    np.testing.assert_allclose(df[COLUMNS], rows[p.SHORT[:8]], atol=1e-12, rtol=0)
    return df.reset_index().assign(candidate=choices[name])


def finish(choices, old, added, new):
    cand = new.set_index(['token', 'candidate'], verify_integrity=True)
    audit = cand.loc[[(t,k) for t in added for k in range(64)], COLUMNS].to_numpy(float).reshape(39,64,8)
    ai = np.array([POS[t] for t in added])
    for m in old:
        np.testing.assert_allclose(audit[np.arange(len(ai)), choices[m][ai]], old[m].loc[added, p.SHORT[:8]],
                                   atol=1e-12, rtol=0)
    sha = write_arrays(DEST/'audit.npz', tokens=added, names=p.SHORT[:8], metrics=audit,
                       **{m: s[ai] for m, s in choices.items()})
    atomic_json(DEST/'audit.json', dict(binding=BINDING, sha256=sha, frames=len(added), reruns=39*64))
    data = pd.concat([new, *(prior(m, choices, old[m]) for m in old)], ignore_index=True)
    data = data.drop_duplicates(['token', 'candidate']).set_index(['token', 'candidate'])
    score.PLAN = PLAN
    for name in METHODS:
        root = DEST/'full'/name
        keys = list(zip(C['tokens'], choices[name]))
        joined = data.loc[keys].reset_index().drop(columns='candidate')
        EQ(joined.token.values, C['tokens'])
        # Recompute both EC and the parent-dependent successor weights over all groups.
        export, chains, scores, checks = score.aggregate(joined, PLAN['groups'], instantiate(CFG.proposal_sampling))
        sample = pd.read_csv(DEST/'smoke'/name/'tokens.csv', dtype={'token':str}).set_index('token')
        np.testing.assert_allclose(export.set_index('token').loc[sample.index,p.SHORT], sample[p.SHORT],
                                   rtol=0, atol=1e-12)
        for m in old:
            same = choices[name] == choices[m]
            np.testing.assert_allclose(joined.loc[same, COLUMNS], old[m].loc[same, p.SHORT[:8]], rtol=0, atol=1e-12)
        atomic_bytes(root/'tokens.csv', export.to_csv(index=False).encode())
        atomic_bytes(root/'chains.csv', chains.to_csv(index=False).encode())
        checks['smoke_equal'] = len(sample)
        atomic_json(root/'passed.json', dict(passed=True, valid=len(export), pairs=len(chains)//2,
                    binding=BINDING, checks=checks, scores=scores, hashes={k:digest(root/k) for k in
                    ('predictions.npz','inference_verified.json','tokens.csv','chains.csv')}))
        print(name, scores, checks)
    score.cpu_only()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=26)
    args = parser.parse_args()
    choices, old, added = setup()
    for method in METHODS:
        smoke(method, choices, min(8, args.workers))
    finish(choices, old, added, collect(batches(choices, added), args.workers))
