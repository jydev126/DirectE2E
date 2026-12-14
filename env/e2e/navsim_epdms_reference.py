"""Run the upstream Agent-based path on complete adjacent pairs crossing block boundaries."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import open_dict
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.planning.script import run_pdm_score_one_stage as reference
from env.e2e.listwise_cache import digest, read, atomic_json, atomic_bytes, identity
from env.e2e.navsim_epdms_cache import official_config, cpu_only
from env.e2e.navsim_epdms import RAW, COLUMNS, SHORT


class Replay:
    requires_scene = True

    def initialize(self):
        pass

    def get_sensor_config(self):
        return SensorConfig.build_no_sensors()

    def compute_trajectory(self, agent_input, scene):
        return Trajectory(poses=PRED[scene.scene_metadata.initial_token])


def main(args):
    global PRED
    cache, out, work = args.cache, args.out, args.work
    cfg = official_config()
    protocol = read(out/'protocol.json')
    assert digest(out/'predictions.npz') == protocol['predictions']
    a = read(cache/'plan.json')
    blocks = a['blocks']
    chosen, history, raw_ref = {}, {}, {}
    for i in range(1,min(80,len(blocks))):
        left, right = blocks[i-1], blocks[i]
        first, second = left[-1], right[0]
        paths = [out/'scores'/(g[0]+'.npz') for g in [left,right]]
        if not all(p.with_suffix('.json').exists() for p in paths):
            continue
        items = [read(cache/'blocks'/(g[0]+'.json'))['records'][t] for g,t in [(left,first),(right,second)]]
        x,y = items
        if x['log']!=y['log'] or x['log'] in history or not 0 < y['time_us']-x['time_us'] < 550000:
            continue
        history[x['log']] = [first,second]
        for tok, rec, path, j in zip([first,second],items,paths,[-1,0]):
            assert digest(path) == read(path.with_suffix('.json'))['sha256']
            with np.load(path) as f:
                assert f['tokens'][j] == tok
                raw_ref[tok] = f['raw'][j], f['states'][j]
            chosen[tok] = rec
        if len(history) == 4:
            break
    assert len(history) == 4
    work.mkdir(exist_ok=True,parents=True)
    atomic_bytes(work/'metadata/metric_cache.csv',('file_name\n'+''.join(v['path']+'\n' for v in chosen.values())).encode())
    with open_dict(cfg):
        cfg.metric_cache_path = str(work)
        cfg.agent = {'_target_': '__main__.Replay'}
    spec = [dict(log_file=k, tokens=v, cfg=cfg) for k,v in history.items()]
    print(history,flush=True)
    result = {}
    with np.load(out/'predictions.npz') as data:
        idx = {t:i for i,t in enumerate(data['tokens'])}
        poses=data['poses']
        for j,method in enumerate(data['methods']):
            PRED = {tok:poses[idx[tok],j] for tok in chosen}
            df = pd.concat(reference.run_pdm_score(spec))
            assert set(df.token)==set(chosen) and len(df)==len(chosen) and df.valid.all()
            errors = [0.,0.]
            for _,row in df.iterrows():
                raw, state = raw_ref[row.token]
                errors[0] = max(errors[0], float(np.max(np.abs(raw[j]-np.hstack([row[k] for k in RAW])))))
                errors[1] = max(errors[1], float(np.max(np.abs(state[j]-row.ego_simulated_states))))
            assert max(errors)<1e-12,errors
            mapping = reference.infer_start_adjacent_mapping(df)
            assert mapping == {v[1]:v[0] for v in history.values()}
            df = reference.create_scene_aggregators(mapping,df,instantiate(cfg.simulator.proposal_sampling))
            df = reference.compute_final_scores(df)
            result[str(method)] = dict(max_raw_error=errors[0],max_state_error=errors[1],
                second_frames={r.token:dict(zip(SHORT,[float(r[k]) for k in COLUMNS])) for _,r in df.iterrows() if r.token in mapping})
            print(method,errors,flush=True)
    cpu_only()
    atomic_json(work/'verified.json',dict(passed=True,binding=identity(protocol),pairs=history,reference=result,source=digest(__file__)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for arg in ('cache','out','work'):
        parser.add_argument('--'+arg,required=True,type=Path)
    main(parser.parse_args())
