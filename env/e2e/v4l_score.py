"""CPU-only scoring of the locked best EMA. v1 on 5090 host, v2 on shared CPU host."""
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from env.e2e.listwise_cache import digest, immutable_json, read
from env.e2e.v4b_stage2 import NAMES, metadata, metrics_summary, score_one, write_arrays

ROOT = Path('eval_results/e2e/navsim_v4l')
TRAIN = Path('work_dirs/e2e/navsim_v4l/train')
METHOD = 'v4l'


def merge(root, tokens, ck):
    n = len(tokens)
    selected = np.empty(n, dtype=np.int64)
    poses = np.empty((n, 8, 3), dtype=np.float32)
    for rank in range(8):
        ids = np.arange(rank, n, 8)
        with np.load(root / f'rank_{rank}.npz') as part:
            assert part['checkpoint_sha256'].item() == ck
            np.testing.assert_array_equal(part['index'], ids)
            np.testing.assert_array_equal(part['tokens'], tokens[ids])
            assert part['poses'].shape == (len(ids), 8, 3) and part['selected'].shape == (len(ids),)
            selected[ids], poses[ids] = part['selected'], part['poses']
    assert np.isfinite(poses).all() and selected.min() >= 0 and selected.max() < 64
    return selected, poses


def navtest(ck):
    from navsim.common.dataloader import MetricCacheLoader
    root = ROOT / 'navtest'
    tokens, logs, target, _ = metadata()
    sel, poses = merge(root, tokens, ck)
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens)
    assert all(Path(paths[t]).parents[2].name == l for t, l in zip(tokens, logs, strict=True))
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    with ProcessPoolExecutor(max_workers=24) as pool:
        scores = np.array(list(pool.map(score_one, zip(records, poses, strict=True), chunksize=8)))
    summary = metrics_summary(scores)
    ade = np.linalg.norm(poses[..., :2] - target[..., :2].astype(float), axis=-1).mean(-1)
    sha = write_arrays(root/'predictions.npz', tokens=tokens, logs=logs, methods=[METHOD], poses=poses[:, None],
                       ade=ade[:, None], pdms=scores[:, 6:7], selected=sel[:, None], metrics=scores[:, None], names=NAMES)
    immutable_json(root/'frozen.json', dict(methods=[METHOD], checkpoint=ck, predictions_sha256=sha,
                   frames=len(tokens), logs=len(set(logs)), v1=summary, source=digest(__file__)))
    print(summary)


def hard(mode, ck):
    import protocol as p
    import score
    plan = p.read_plan()
    order = p.flatten(plan['smoke'])
    if mode == 'full':
        first = set(order)
        order.extend(t for t in p.flatten(plan['groups']) if t not in first)
    tokens = np.array(order)
    root = ROOT/'navhard'/mode
    sel, poses = merge(root, tokens, ck)
    if mode == 'full':
        with np.load(root.parent/'smoke/predictions.npz') as old:
            for name, x in [('tokens', tokens), ('selected', sel), ('poses', poses)]:
                np.testing.assert_array_equal(old[name], x[:32])
    sha = write_arrays(root/'predictions.npz', tokens=tokens, selected=sel, poses=poses)
    immutable_json(root/'inference_verified.json', dict(sha256=sha, checkpoint=ck, plan=plan['binding'],
                   frames=len(tokens), source=digest(__file__)))
    groups = plan['smoke' if mode == 'smoke' else 'groups']
    pred = dict(zip(tokens.tolist(), poses))
    score.scope = lambda *_: (groups, root.resolve())
    score.predictions = lambda *_: (pred, sha)
    globals()['Replay'] = score.Replay
    score.main(SimpleNamespace(model=METHOD, mode=mode, workers=24))
    result = read(root/'passed.json')
    assert result['passed'] and result['valid'] == len(tokens)


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and __debug__
    ck = read(TRAIN/'best.json')['checkpoint_sha256']
    assert digest(TRAIN/'best.pth') == ck
    if sys.argv[1] == 'navtest':
        navtest(ck)
    else:
        assert sys.argv[1] in ('smoke', 'full')
        hard(sys.argv[1], ck)
