"""CPU-only paired val audit for the explicitly stopped P1 B1 run."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from env.e2e.p1_watch import (BASE, P1, ROOT, TRAIN, WATCH, OUT, NAMES, load,
                              digest, dump, validate, val_records)
from env.navsim.eval_all64_pdms import _score_token_all64

OUT8 = OUT / 'epoch_8'
AUDIT = OUT8 / 'paired'
LEGACY = ROOT/'ep8_source'/P1['base']
WEIGHTS = (0., .05, .1, .2, .4, .8)
MODES = {'raw': {}, 'cap': dict(T_hw=2., im_clip=.4),
         'temp': dict(T_hw=2., T_im=1.5), 'temp4': dict(T_hw=2., T_im=4.)}


def legacy_records():
    # The shared checkout now points to V4.1. Only reuse original V2-A exports.
    v4 = Path('work_dirs/e2e/navsim_v4_kinematic/gate_b/release.json')
    release = load(TRAIN/'release.json')
    assert digest(v4) == release['v4_release']
    assert digest(LEGACY) == load(v4)['source_sha256'][P1['base']]
    cfg = load(LEGACY)
    assert cfg['cache'] == 'work_dirs/navsim/v2a/cache'
    assert cfg['road_cache'] == 'work_dirs/navsim/road_sdf_v4_76m'
    manifest = digest(Path(cfg['manifests'])/'val_manifest.json')
    for root in (OUT8, Path(cfg['eval_dir'])/'epoch_8'):
        assert load(root/'geometry.json')['manifest_sha256'] == manifest
    for name, sha in release['sources'].items():
        frozen = ROOT/'ep8_source'/name
        assert digest(frozen if frozen.exists() else name) == sha, name
    BASE.update(cfg)
    return val_records(dict(cfg, v4_config=LEGACY))


def accept(records):
    assert (ROOT/'train.exit').read_text().strip() == '1'
    assert 'Process 2162312 got signal: 15' in (ROOT/'train.log').read_text()
    release = load(TRAIN/'release.json')
    for gate in ('gate0', 'gate1'):
        path = ROOT/gate/'summary.json'
        assert load(path)['passed'] and digest(path) == release[gate]
    with (TRAIN/'iterations.jsonl').open() as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line)
            assert row['update'] == n and row['epoch'] == (n-1)//2660+1 and row['finite']
    assert n == 31236
    history = load(WATCH/'state.json')['history']
    assert [r['epoch'] for r in history] == [2, 4, 6, 8, 10, 11]
    for row in history:
        assert validate(row['epoch'], records) == row
    assert history[3]['checkpoint_sha256'] == 'd1ceb145113aa13e595125734d022eda61ab148f613d3f3072e8f54936a9166a'
    receipt = dict(reason='user_stop_and_select_ep8', updates=n, train_exit=1,
                   selected=history[3], history=history, release=digest(TRAIN/'release.json'))
    path = TRAIN/'early_stop.json'
    if not path.exists():
        dump(path, receipt)
    assert load(path) == receipt
    print('verified', n, history[3], flush=True)


def score(job):
    row, poses = job
    assert digest(Path(row['path'])) == row['sha256']
    token, m = _score_token_all64((row['token'], row['path'], poses))
    assert token == row['token'] and m.shape == (len(poses), 7) and np.isfinite(m).all()
    return m


def run():
    records = legacy_records()
    accept(records)
    from env.e2e.v4p1_eval import rescore
    with np.load(OUT8/'candidates.npz') as f:
        v = dict(f)
    for key in ('z_prog', 'z_im', 'z_road', 'z_col', 'z_hw'):
        assert v[key].shape == (18179, 64) and np.isfinite(v[key]).all()
    params = load(OUT8/'geometry.json')['inference']
    choices = np.stack([rescore(v, dict(params, **mode) | {'w_prog': weight})
                        for mode in MODES.values() for weight in WEIGHTS], axis=1)
    sel = v['selected']
    np.testing.assert_array_equal(choices[:, 2], sel)
    native = np.load(WATCH/'epoch_8.npz')['metrics']
    unique = [np.unique(a[a != b]) for a, b in zip(choices, sel)]
    changed = [i for i, u in enumerate(unique) if len(u)]
    print('extra', len(changed), sum(map(len, unique)), flush=True)
    results = np.repeat(native[:, None], choices.shape[1], axis=1)
    with ProcessPoolExecutor(max_workers=28) as pool:
        check = changed[::max(1, len(changed)//8)][:8]
        jobs = [(records[i], v['poses'][i, np.r_[sel[i], unique[i]]]) for i in check]
        for i, m in zip(check, pool.map(score, jobs), strict=True):
            np.testing.assert_allclose(m[0], native[i], atol=1e-5, rtol=0)
        print('probe passed', flush=True)
        jobs = [(records[i], v['poses'][i, unique[i]]) for i in changed]
        for j, (i, m) in enumerate(zip(changed, pool.map(score, jobs, chunksize=4), strict=True), 1):
            for idx, metric in zip(unique[i], m, strict=True):
                results[i, choices[i] == idx] = metric
            if j % 1000 == 0:
                print(j, flush=True)
    np.testing.assert_array_equal(results[:, 2], native)
    AUDIT.mkdir(exist_ok=True)
    with (AUDIT/'scores.npz').open('xb') as stream:
        np.savez(stream, tokens=v['tokens'], choices=choices, metrics=results,
                 logs=[r['log'] for r in records], names=NAMES, weights=WEIGHTS, modes=list(MODES),
                 candidates_sha256=digest(OUT8/'candidates.npz'))
    print('scored', flush=True)


if __name__ == '__main__':
    run()
