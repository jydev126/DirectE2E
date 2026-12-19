"""Shared experiment boundaries. The single-frame release remains read-only."""
from pathlib import Path
import numpy as np
import torch

from env.e2e import v5d_common as base
from env.e2e.v5d_common import HEADS, SPLITS, gate_indices, read, save, sha

CONFIG = Path('configs/e2e/navsim_v5d_temporal.json')
WORK = Path('work_dirs/e2e/navsim_v5d_temporal')
CACHE = WORK/'cache'
EVAL = Path('eval_results/e2e/navsim_v5d_temporal')
FLAGS = dict(global_history=True, ray_features=True, road_history=True)


def config():
    expected = dict(base.config(), planner='V5-D-Temporal', work_dir=str(WORK), eval_dir=str(EVAL),
                    cache_dir=str(CACHE), index='work_dirs/navsim/v4.1/gt/navtrain.sqlite',
                    world_size=8, per_device_batch_size=4, workers=4, val_batch=4, val_workers=3,
                    temporal=FLAGS, history_dropout=.25, early_stop_drops=2)
    if read(CONFIG) != expected:
        raise ValueError('V5-D-Temporal contract drift')
    return expected


def build(cfg, **flags):
    base.planner_type()
    from directe2e_heads.temporal_v5d import TemporalHead
    with np.load(cfg['control_anchors']) as f:
        return TemporalHead(read(cfg['v4_config'])['energy'], torch.from_numpy(f['z0']),
                            **dict(cfg['temporal'], **flags))


def sources():
    files = [CONFIG, HEADS/'temporal_v5d.py', Path('env/cuda5090-env.sh'),
             Path('env/e2e/build_v5b_cache.py')]
    files += [p for p in Path('env/e2e/v5dt').iterdir() if p.suffix in ('.sh', '.py')
              and p.name not in ('evaluate.py', 'analysis.py', 'eval.sh', 'eta.py')]
    return {**base.sources(), **{str(p): sha(p) for p in files}}


def early_stop(curve):
    return (len(curve) >= 3 and
            curve[-3]['val_score'] > curve[-2]['val_score'] > curve[-1]['val_score'])


def keep_history(n, rng):
    return torch.rand(n, generator=rng) >= .25
