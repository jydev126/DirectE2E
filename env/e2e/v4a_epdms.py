"""Paired, one-stage NAVSIM v2 scores on val. Never invoke the navtest entry points."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path

import hydra
from hydra.utils import instantiate
import navsim
import numpy as np
import pandas as pd

from env.e2e import navsim_epdms as scorer, navsim_epdms_cache as cache
from env.e2e.listwise_cache import identity, immutable_json
from env.e2e.v4a_policy import AUTO, SUFFIX, evaluation, read, save, sha, root
from env.e2e.v4a_val import slices, summarize


def configure(base, out):
    cache.cpu_only()
    src = Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim'
    assert Path(navsim.__file__).resolve().parent == src.resolve() and src.parent.name == 'navsim-0a380a9'
    with hydra.initialize_config_dir(config_dir=str(src/'planning/script/config/pdm_scoring'), version_base=None):
        cfg = hydra.compose(config_name='default_run_pdm_score',
                            overrides=['experiment_name=v4a_val', 'train_test_split=navtrain'])
    spec = instantiate(cfg.train_test_split.scene_filter)
    assert cfg.traffic_agents == 'non_reactive' and cfg.scorer.config.human_penalty_filter
    assert cfg.proposal_sampling.num_poses == 40 and cfg.proposal_sampling.interval_length == .1
    assert spec.num_history_frames == 4 and not spec.include_synthetic_scenes
    tokens = base['tokens'].tolist()
    logs = sorted(set(base['logs'].tolist()))
    assert len(logs) == 214 and len(set(tokens)) == len(tokens) == 18179
    spec.log_names, spec.tokens = logs, tokens
    raw = Path(cfg.navsim_log_path)
    assert raw.name == 'trainval'
    # The v1 split identifies the exact validation frames. Only the four
    # seconds required by the official one-stage simulator can enter scoring.
    def load():
        return cache.SceneLoader(data_path=raw, original_sensor_path=None, scene_filter=spec,
                                 sensor_config=cache.SensorConfig.build_no_sensors())
    loader = load()
    missing = len(set(tokens) - set(loader.tokens))
    if missing:
        del loader
        spec.num_future_frames = 8
        loader = load()
    assert set(tokens) == set(loader.tokens) and len(loader.tokens) == 18179
    groups = loader.get_tokens_list_per_log()
    assert sorted(groups) == logs
    pair = next([a, b] for log in logs for a, b in zip(groups[log], groups[log][1:])
                if 0 < loader.scene_frames_dicts[b][3]['timestamp']-loader.scene_frames_dicts[a][3]['timestamp'] < 550000)
    binding = dict(tokens=identity(tokens), future_frames=spec.num_future_frames, with_short_tail=missing,
                   navsim=identity(cache.upstream()), processor=sha(cache.__file__),
                   logs={name: sha(raw/(name+'.pkl')) for name in logs},
                   maps={p.name: sha(p) for p in sorted(Path(os.environ['NUPLAN_MAPS_ROOT']).rglob('*.gpkg'))})
    cache.CACHE = (out/'cache').resolve()
    cache.LOADER, cache.SAMPLING, cache.BINDING = loader, instantiate(cfg.proposal_sampling), identity(binding)
    immutable_json(cache.CACHE/'identity.json', binding)
    # The existing scorer accepts its experiment context as module globals.
    # These assignments are confined to this CPU-only v2 subprocess and its fork pool.
    scorer.N, scorer.LOGS = len(tokens), len(logs)
    scorer.SETTINGS, scorer.CACHE, scorer.OUT = cfg, cache.CACHE, out
    scorer.PLAN, scorer.INDEX = dict(binding=cache.BINDING), {t: i for i, t in enumerate(tokens)}
    scorer.LOG, scorer.METHODS = base['logs'], ['V4', 'V4-A']
    print('val', len(tokens), len(logs), 'future', spec.num_future_frames, 'short tails', missing,
          'pair', pair, flush=True)
    return pair


def score_block(tokens):
    cache.build(tokens)
    return scorer.simulate(tokens)


def collect(path):
    if sha(path) != read(path.with_suffix('.json'))['sha256']:
        raise ValueError('Corrupt v2 block')
    with np.load(path) as arr:
        return dict(arr)


def compare(mode, base, pred, out, stats):
    table = {}
    for name, data in zip(scorer.METHODS, (base, pred), strict=True):
        rows = pd.read_csv(out/(name+'.csv'), dtype={'token': str}, float_precision='round_trip')
        assert rows.token.is_unique and len(rows) == 18179
        rows = rows.set_index('token').loc[data['tokens']]
        np.testing.assert_array_equal(rows.selected.values, data['selected'])
        np.testing.assert_allclose(rows.pdms_v1.values, data['metrics'][:, -1], rtol=0, atol=1e-12)
        est = rows.EPDMS.values
        assert np.isfinite(est).all() and abs(est.mean()-stats[name]['mean']['EPDMS']) < 1e-10
        table[name] = dict(v1=summarize(data)['metrics'], v2=stats[name],
                           speeds=slices(data['speed'], data['metrics'][:, -1], est))
    assert stats['V4']['pairs'] == stats['V4-A']['pairs']
    result = dict(mode=mode, split='navtrain val', frames=18179, logs=214,
                  binding=scorer.BINDING, best=read(root(mode)/'train/completed.json')['best'], table=table)
    save(out/'comparison.json', result)
    return result


def main(mode, probe):
    base_path = AUTO/'val_probe/v4.npz'
    assert sha(base_path) == read(AUTO/'val_probe/v1_probe.json')['sha256']
    with np.load(base_path) as f:
        base = dict(f)
    if probe:
        out, pred = AUTO/'val_probe/v2', base
    else:
        best = evaluation(mode)/'best'
        out = best/'epdms'
        assert sha(best/'scores.npz') == read(best/'metrics.json')['scores_sha256']
        with np.load(best/'scores.npz') as f:
            pred = dict(f)
        for key in ('tokens', 'logs', 'speed'):
            np.testing.assert_array_equal(base[key], pred[key])
        assert read(root(mode)/'train/completed.json')['replay_sha256'] == sha(best/'scores.npz')
    (out/'scores').mkdir(parents=True, exist_ok=True)
    pair = configure(base, out)
    scorer.PRED, scorer.ADE, scorer.CHOICE, scorer.PDMS = [
        np.stack([base[k], pred[k]], axis=1) for k in ('poses', 'ade', 'selected', 'metrics')]
    scorer.PDMS = scorer.PDMS[:, :, -1]
    scorer.BINDING = identity(dict(cache=cache.BINDING, scorer=sha(scorer.__file__), entry=sha(__file__),
                                  v4=sha(base_path), v4a=None if probe else sha(best/'scores.npz')))
    gc.collect()
    gc.freeze()
    if probe:
        cache.build(pair)
        part = scorer.simulate(pair, verify=True)
        a, b = (scorer.finalize((j, [part], True))[1] for j in range(2))
        assert a == b and a['pairs'] == 1
        result = dict(passed=True, tokens=pair, coverage=scorer.N, logs=scorer.LOGS,
                      cache=cache.BINDING, entry=sha(__file__), **a)
        save(AUTO/'val_probe/v2_probe.json', result)
        print(json.dumps(result))
        return
    tokens = base['tokens'].tolist()
    blocks = [tokens[i:i+32] for i in range(0, len(tokens), 32)]
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('fork')) as pool:
        count = 0
        for i, (n, _) in enumerate(pool.map(score_block, blocks)):
            count += n
            if i % 10 == 0:
                print('v2 scored', count, flush=True)
    assert count == 18179
    parts = [collect(out/'scores'/(block[0]+'.npz')) for block in blocks]
    np.testing.assert_array_equal(np.concatenate([p['tokens'] for p in parts]), base['tokens'])
    stats = dict(scorer.finalize((j, parts, False)) for j in range(2))
    result = compare(mode, base, pred, out, stats)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--probe', action='store_true')
    choice.add_argument('--mode', choices=SUFFIX)
    args = p.parse_args()
    main(args.mode, args.probe)
