"""CPU scoring of frozen V4-A trajectories against V4's original caches."""
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from env.e2e.v4a_export import ROOT, HARD, METHOD, CK, hard_inputs, merge
from env.e2e.listwise_cache import immutable_json, digest, read
from env.e2e.v4b_stage2 import EQ, NAMES, metadata, evaluate, metrics_summary, score_one, write_arrays


def pdms():
    from navsim.common.dataloader import MetricCacheLoader
    root = ROOT/'navtest'
    tokens, logs, target, _ = metadata()
    c = merge(root, tokens, digest(ROOT/'epoch_9/scores.npz'))
    sel = c['selected'][:, None]
    poses = c['poses'][np.arange(len(sel))[:, None], sel]
    ade = np.linalg.norm(poses[..., :2]-target[:, None, :, :2].astype(float), axis=-1).mean(-1)
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens)
    assert all(Path(paths[t]).parent.name == t and Path(paths[t]).parents[2].name == l
               for t, l in zip(tokens, logs, strict=True))
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    probe = score_one((records[0], poses[0, 0]))
    metrics_summary(np.array([probe]))
    scores = evaluate(records, c, sel)
    EQ(scores[0, 0], probe)
    summary = metrics_summary(scores[:, 0])
    sha = write_arrays(root/'predictions.npz', tokens=tokens, logs=logs, methods=[METHOD],
                       poses=poses, ade=ade, pdms=scores[..., 6], selected=sel, metrics=scores, names=NAMES)
    immutable_json(root/'frozen.json', dict(methods=[METHOD], checkpoint=CK, predictions_sha256=sha,
                   frames=len(tokens), logs=len(set(logs)), v1=summary, source=digest(__file__)))
    print(summary)


def hard(mode):
    p, plan, tokens = hard_inputs(mode)
    import score
    assert Path(score.__file__).resolve() == (HARD/'score.py').resolve()
    root = ROOT/'navhard'/mode
    c = merge(root, tokens, plan['binding'])
    sel = c['selected']
    poses = c['poses'][np.arange(len(tokens)), sel]
    if mode == 'full':
        with np.load(root.parent/'smoke/predictions.npz') as old:
            for name, x in [('tokens', tokens), ('selected', sel), ('poses', poses)]:
                EQ(old[name], x[:32])
    sha = write_arrays(root/'predictions.npz', tokens=tokens, selected=sel, poses=poses)
    immutable_json(root/'inference_verified.json', dict(sha256=sha, checkpoint=CK, plan=plan['binding'],
                   frames=len(tokens), export=read(root/'rank_0.json')['export'], source=digest(__file__)))
    groups = plan['smoke' if mode == 'smoke' else 'groups']
    pred = dict(zip(tokens.tolist(), poses))
    score.scope = lambda *_: (groups, root.resolve())
    score.predictions = lambda *_: (pred, sha)
    globals()['Replay'] = score.Replay
    score.main(SimpleNamespace(model=METHOD, mode=mode, workers=24))


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and __debug__
    if sys.argv[1] == 'pdms':
        pdms()
    else:
        hard(sys.argv[1])
