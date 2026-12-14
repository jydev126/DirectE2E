"""Score frozen NAVSIM navtest trajectories with v2's official one-stage functions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import lzma
import multiprocessing as mp
from pathlib import Path
import pickle
import time

from hydra.utils import instantiate
import numpy as np
import pandas as pd

from navsim.common.dataclasses import Trajectory
from navsim.common.enums import SceneFrameType
from navsim.planning.script.run_pdm_score_one_stage import (
    compute_final_scores, create_scene_aggregators, infer_start_adjacent_mapping, pdm_score,
)

from env.e2e.listwise_cache import atomic_json, digest, identity, immutable_json, read
from env.e2e.navsim_epdms_cache import N, LOGS, cpu_only, official_config, upstream

COLUMNS = ['no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
           'traffic_light_compliance', 'ego_progress', 'time_to_collision_within_bound',
           'lane_keeping', 'history_comfort', 'two_frame_extended_comfort', 'score']
SHORT = ['NC', 'DAC', 'DDC', 'TLC', 'EP', 'TTC', 'LK', 'HC', 'EC', 'EPDMS']
RAW = COLUMNS[:8] + ['multiplicative_metrics_prod', 'weighted_metrics', 'weighted_metrics_array']


def simulate(tokens, verify=False):
    """A fresh cache object for each distinct prediction: the scorer updates its observation."""
    cpu_only()
    start = time.monotonic()
    cfg = SETTINGS
    sim = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    sampling = sim.proposal_sampling
    assert sampling == scorer.proposal_sampling
    traffic = instantiate(cfg.traffic_agents_policy.non_reactive, sampling)
    src = CACHE/'blocks'/(tokens[0]+'.json')
    block = read(src)
    assert list(block['records']) == tokens and block['binding'] == PLAN['binding']
    values, states, times, calls = [], [], [], 0
    for t, rec in block['records'].items():
        i = INDEX[t]
        assert rec['log'] == LOG[i]
        data = Path(rec['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == rec['sha256']
        raw = lzma.decompress(data)
        times.append(rec['time_us'])
        seen, metrics, trajectories = {}, [], []
        for poses in PRED[i]:
            key = poses.tobytes()
            if key not in seen or verify:
                cache = pickle.loads(raw)
                assert cache.file_path.parent.name == t and cache.log_name == rec['log']
                assert cache.timepoint.time_us == times[-1] and cache.scene_type == SceneFrameType.ORIGINAL
                row, state = pdm_score(cache, Trajectory(poses=poses), sampling, sim, scorer, traffic)
                assert len(row) == 1 and state.shape[0] == 41 and np.isfinite(state).all()
                values_one = np.hstack([row[k].iloc[0] for k in RAW])
                assert values_one.shape == (19,) and np.isfinite(values_one).all()
                np.testing.assert_array_equal(values_one[14:], [5,5,2,2,2])
                if key in seen:
                    np.testing.assert_array_equal(values_one, seen[key][0])
                    np.testing.assert_array_equal(state, seen[key][1])
                seen[key] = (values_one, state.copy())
                calls += 1
            metrics.append(seen[key][0])
            trajectories.append(seen[key][1])
        values.append(metrics)
        states.append(trajectories)
    cpu_only()
    arrays = dict(tokens=np.array(tokens), time_us=np.array(times), raw=np.array(values), states=np.array(states))
    if verify:
        return arrays
    path = OUT/'scores'/(tokens[0]+'.npz')
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    atomic_json(path.with_suffix('.json'),dict(binding=BINDING,cache_index=digest(src),sha256=digest(path),
                frames=len(tokens),calls=calls,seconds=time.monotonic()-start))
    return len(tokens), calls


def finalize(args):
    """Apply EC after joining the entire split, including pairs spanning block boundaries."""
    j, groups, is_probe = args
    tokens = np.concatenate([g['tokens'] for g in groups])
    idx = [INDEX[t] for t in tokens]
    times = np.concatenate([g['time_us'] for g in groups])
    raw = np.concatenate([g['raw'][:,j] for g in groups])
    states = np.concatenate([g['states'][:,j] for g in groups])
    assert len(tokens) == len(set(tokens)) == (2 if is_probe else N)
    df = pd.DataFrame(raw[:,:9], columns=RAW[:9])
    df['weighted_metrics'] = list(raw[:,9:14])
    df['weighted_metrics_array'] = list(raw[:,14:19])
    df['ego_simulated_states'] = list(states)
    df['token'], df['log_name'], df['start_time'] = tokens, LOG[idx], times*1e-6
    df['frame_type'] = SceneFrameType.ORIGINAL
    df['valid'] = True
    pairs = infer_start_adjacent_mapping(df)
    assert pairs
    df = create_scene_aggregators(pairs,df,instantiate(SETTINGS.simulator.proposal_sampling))
    df = compute_final_scores(df)
    df['previous_token'] = df.token.map(pairs).fillna('')
    np.testing.assert_array_equal(df.token, tokens)
    check = df[COLUMNS].to_numpy(dtype=float)
    ec = check[:,8]
    mask = np.isfinite(ec)
    np.testing.assert_array_equal(mask,df.token.isin(pairs))
    finite = check.copy()
    finite[~mask,8] = 0
    assert np.isfinite(finite).all() and finite.min() >= 0 and finite.max() <= 1 + 1e-12
    independent = finite[:,:4].prod(1) * (finite[:,4:9] @ [5,5,2,2,2]) / (14 + 2*mask)
    error = float(np.abs(independent - check[:,9]).max())
    assert error < 1e-12
    name = METHODS[j]
    info = dict(n=len(tokens), pairs=len(pairs), max_formula_error=error)
    if not is_probe:
        path = OUT/(name+'.csv')
        df['ade_m'] = ADE[idx,j]
        df['pdms_v1'] = PDMS[idx,j]
        df['start_us'] = times
        df['selected'] = CHOICE[idx,j]
        columns = ['token','log_name','start_us','previous_token','valid','selected','ade_m','pdms_v1',*COLUMNS]
        df[columns].sort_values('token').rename(columns=dict(zip(COLUMNS,SHORT))).to_csv(path,index=False)
        info.update(sha256=digest(path),mean=dict(zip(SHORT,np.nanmean(check,axis=0).tolist())),
                    zeros=int((check[:,9]==0).sum()))
    return name, info


def wait_cache():
    if (CACHE.parent/'cache.exit').exists():
        raise RuntimeError('Missing cache data after builder exit, see cache.log')
    time.sleep(3)


def main(a):
    global SETTINGS, PLAN, INDEX, OUT, CACHE, BINDING, PRED, LOG, METHODS, ADE, PDMS, CHOICE
    start = time.monotonic()
    OUT, CACHE = a.out, a.cache
    SETTINGS = official_config()
    PLAN = read(CACHE/'plan.json')
    dataset = read(CACHE/'identity.json')
    assert identity(dataset) == PLAN['binding'] and upstream() == dataset['navsim']
    probe = read(CACHE/'probe.json')
    assert probe['passed'] and probe['binding'] == PLAN['binding']
    assert PLAN['probe'] == probe['tokens']
    blocks = [PLAN['probe'],*PLAN['blocks']]
    flat = [t for b in blocks for t in b]
    assert len(flat) == len(set(flat)) == N and set(flat) == set(SETTINGS.train_test_split.scene_filter.tokens)
    frozen = read(a.predictions.parent/'frozen.json')
    assert frozen['predictions_sha256'] == digest(a.predictions)
    with np.load(a.predictions) as d:
        PRED, LOG, METHODS = d['poses'], d['logs'], d['methods'].tolist()
        ADE, PDMS, CHOICE = d['ade'], d['pdms'], d['selected']
        INDEX = {t:i for i,t in enumerate(d['tokens'])}
    assert METHODS == frozen['methods'] and set(INDEX) == set(flat) and len(set(LOG)) == LOGS
    assert PRED.shape == (N,len(METHODS),8,3) and np.isfinite(PRED).all()
    binding = dict(cache=PLAN['binding'],source=digest(__file__),predictions=digest(a.predictions),
                   frozen=digest(a.predictions.parent/'frozen.json'),methods=METHODS)
    BINDING = identity(binding)
    immutable_json(OUT/'protocol.json',binding)
    (OUT/'scores').mkdir(parents=True,exist_ok=True)
    trial = simulate(PLAN['probe'], verify=True)
    checks = dict(finalize((j,[trial],True)) for j in range(len(METHODS)))
    assert all(r['pairs'] == 1 for r in checks.values())
    atomic_json(OUT/'probe.json',dict(binding=BINDING,passed=True,checks=checks))
    print('EPDMS preflight passed',checks,flush=True)
    gc.collect()
    gc.freeze()
    ctx = mp.get_context('fork')
    pending = {b[0]:b for b in blocks}
    ready = set()
    scored = calls = 0
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as pool:
        jobs = {}
        try:
            while pending or jobs:
                if pending and len(jobs) < 2*a.workers:
                    ready.update(p.stem for p in (CACHE/'blocks').glob('*.json'))
                    for first in list(pending):
                        if first not in ready:
                            continue
                        b = pending.pop(first)
                        meta = OUT/'scores'/(first+'.json')
                        if meta.exists():
                            prior = read(meta)
                            assert prior['binding'] == BINDING and prior['cache_index'] == digest(CACHE/'blocks'/meta.name)
                            scored += prior['frames']
                            calls += prior['calls']
                        else:
                            jobs[pool.submit(simulate,b)] = first
                        if len(jobs) >= 2*a.workers:
                            break
                if jobs:
                    done = next(as_completed(jobs))
                    jobs.pop(done)
                    count, runs = done.result()
                    scored += count
                    calls += runs
                    print('scored',scored,N,'calls',calls,'seconds',round(time.monotonic()-start,1),flush=True)
                elif pending:
                    wait_cache()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    assert scored == N
    while not (CACHE/'completed.json').exists():
        wait_cache()
    complete = read(CACHE/'completed.json')
    assert complete['samples'] == N and complete['binding'] == PLAN['binding']
    print('Joining full logs',flush=True)
    groups, records = [], {}
    for b in blocks:
        path = OUT/'scores'/(b[0]+'.npz')
        check = read(path.with_suffix('.json'))
        source = CACHE/'blocks'/(b[0]+'.json')
        assert check['sha256'] == digest(path) and check['cache_index'] == digest(source)
        assert check['binding'] == BINDING
        records.update(read(source)['records'])
        with np.load(path) as f:
            np.testing.assert_array_equal(f['tokens'],b)
            groups.append(dict(f))
    assert identity(records) == complete['files_sha256']
    for key in ('states','raw'):
        np.testing.assert_array_equal(groups[0][key],trial[key])
    cpu_only()
    # Use copy-on-write for the large state tensors, never transfer them via multiprocessing queues.
    global FULL
    FULL = groups
    with ProcessPoolExecutor(max_workers=min(len(METHODS),a.workers),mp_context=ctx) as pool:
        summaries = dict(pool.map(finalize_full,range(len(METHODS))))
    assert len(set(r['pairs'] for r in summaries.values())) == 1
    atomic_json(OUT/'verified.json',dict(binding=BINDING,frames=scored,logs=LOGS,workers=a.workers,
                pdm_calls=calls,seconds=time.monotonic()-start,results=summaries))
    print('Complete',summaries,flush=True)


def finalize_full(j):
    cpu_only()
    return finalize((j, FULL, False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache','predictions','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    main(parser.parse_args())
