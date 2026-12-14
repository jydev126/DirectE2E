"""Build an independent NAVSIM v2 navtest metric cache with the upstream processor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
import time

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf

import navsim
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader, MetricCacheLoader
from navsim.common.enums import SceneFrameType
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

from env.e2e.listwise_cache import atomic_bytes, atomic_json, digest, identity, immutable_json, read

N, LOGS = 12146, 136


def cpu_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError('Use CPU-only environment with assertions enabled')
    for fd in Path('/proc/self/fd').iterdir():
        try:
            name = os.readlink(fd)
        except FileNotFoundError:
            continue
        assert not name.startswith('/dev/alixpu_ppu'), name


def official_config():
    cpu_only()
    root = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim'
    assert Path(navsim.__file__).resolve().parent == root.resolve()
    with hydra.initialize_config_dir(config_dir=str(root / 'planning/script/config/pdm_scoring'), version_base=None):
        cfg = hydra.compose(config_name='default_run_pdm_score',
                            overrides=['experiment_name=navtest_epdms', 'train_test_split=navtest'])
    spec = cfg.train_test_split.scene_filter
    assert len(set(spec.tokens)) == len(spec.tokens) == N and len(set(spec.log_names)) == LOGS
    assert cfg.traffic_agents == 'non_reactive' and cfg.scorer.config.human_penalty_filter
    assert cfg.proposal_sampling.num_poses == 40 and cfg.proposal_sampling.interval_length == .1
    return cfg


def upstream():
    root = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim'
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*'))
            if p.suffix in ('.py', '.yaml')}


def build(tokens):
    start = time.monotonic()
    # Each worker has a read-only view of the same official scene index (Linux fork).
    path = CACHE / 'blocks' / (tokens[0] + '.json')
    if path.exists():
        block = read(path)
        assert block['binding'] == BINDING and list(block['records']) == tokens
        for r in block['records'].values():
            assert digest(r['path']) == r['sha256']
    else:
        processor = MetricCacheProcessor(str(CACHE), True, SAMPLING)
        records = {}
        for token in tokens:
            scene = LOADER.get_scene_from_token(token)
            scenario = NavSimScenario(scene, map_root=os.environ['NUPLAN_MAPS_ROOT'],
                                      map_version=os.environ['NUPLAN_MAP_VERSION'])
            item = processor.compute_metric_cache(scenario)
            p = item.file_path
            assert scenario.token == token == p.parent.name
            assert item.log_name == p.parents[2].name == scene.scene_metadata.log_name
            assert item.scene_type == SceneFrameType.ORIGINAL and item.human_trajectory is not None
            assert item.timepoint.time_us == LOADER.scene_frames_dicts[token][3]['timestamp']
            assert item.past_human_trajectory is not None and np.isfinite(item.human_trajectory.poses).all()
            item.dump()
            records[token] = dict(path=str(p), log=item.log_name, time_us=int(item.timepoint.time_us),
                                  sha256=digest(p), bytes=p.stat().st_size)
            del item, scenario, scene
        cpu_only()
        block = dict(binding=BINDING, records=records)
        atomic_json(path, block)
    gc.collect()
    return block['records'], round(time.monotonic()-start, 2)


def main(a):
    global CACHE, LOADER, SAMPLING, BINDING
    start = time.monotonic()
    CACHE = a.cache.resolve()
    cfg = official_config()
    spec = instantiate(cfg.train_test_split.scene_filter)
    SAMPLING = instantiate(cfg.proposal_sampling)
    maps = Path(os.environ['NUPLAN_MAPS_ROOT'])
    raw = Path(cfg.navsim_log_path)
    print('Checking v2 sources, maps, split and raw logs', flush=True)
    files = sorted(maps.rglob('*.gpkg')) + [maps / 'nuplan-maps-v1.0.json']
    assert len(files) >= 5
    binding = dict(navsim=upstream(), processor=digest(__file__), sampling=OmegaConf.to_container(cfg.proposal_sampling),
                   packages={k:version(k) for k in ('numpy','shapely','scipy','pandas')},
                   maps={str(p):digest(p) for p in files}, raw={l:digest(raw/(l+'.pkl')) for l in spec.log_names})
    BINDING = identity(binding)
    immutable_json(CACHE / 'identity.json', binding)
    LOADER = SceneLoader(data_path=raw, original_sensor_path=None, scene_filter=spec,
                         sensor_config=SensorConfig.build_no_sensors())
    groups = LOADER.get_tokens_list_per_log()
    assert len(LOADER.tokens) == N and set(LOADER.tokens) == set(spec.tokens)
    assert set(groups) == set(spec.log_names) and sum(map(len, groups.values())) == N
    # Preflight on an adjacent pair, before the full pool.
    logs = sorted(groups, key=lambda l: (-len(groups[l]), l))
    pair = next([x,y] for l in logs for x,y in zip(groups[l], groups[l][1:])
                if 0 < LOADER.scene_frames_dicts[y][3]['timestamp']-LOADER.scene_frames_dicts[x][3]['timestamp'] < 550000)
    rest = [t for l in logs for t in groups[l] if t not in pair]
    parts = [rest[i:i+32] for i in range(0, len(rest), 32)]
    immutable_json(CACHE / 'plan.json', dict(binding=BINDING, probe=pair, blocks=parts))
    print('Official navtest coverage verified', N, len(groups), 'probe', pair, flush=True)
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context('fork')) as probe:
        records, seconds = probe.submit(build, pair).result()
    import lzma
    import pickle
    for t, r in records.items():
        with lzma.open(r['path']) as f:
            cache = pickle.load(f)
        assert cache.file_path.parent.name == t and cache.log_name == r['log']
        assert cache.human_trajectory.poses.shape == (8,3) and cache.timepoint.time_us == r['time_us']
        assert len(cache.future_tracked_objects) == SAMPLING.num_poses and cache.route_lane_ids
    atomic_json(CACHE / 'probe.json', dict(binding=BINDING, passed=True, tokens=pair, seconds=seconds))
    print('Cache preflight passed', seconds, flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('fork')) as pool:
        jobs = [pool.submit(build, tokens) for tokens in parts]
        try:
            for job in as_completed(jobs):
                block, dt = job.result()
                assert records.keys().isdisjoint(block)
                records.update(block)
                print('cache',len(records),N,'block_s',dt,'elapsed_s',round(time.monotonic()-start,1),flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    assert set(records) == set(spec.tokens)
    lines = ['file_name'] + [records[t]['path'] for t in sorted(records)]
    atomic_bytes(CACHE/'metadata/metric_cache.csv', ('\n'.join(lines)+'\n').encode())
    assert set(MetricCacheLoader(CACHE).tokens) == set(records)
    cpu_only()
    atomic_json(CACHE/'completed.json', dict(binding=BINDING, samples=len(records), logs=len(groups),
                files_sha256=identity(records), bytes=sum(r['bytes'] for r in records.values()),
                workers=a.workers, seconds=time.monotonic()-start))
    print('complete',read(CACHE/'completed.json'),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    main(parser.parse_args())
