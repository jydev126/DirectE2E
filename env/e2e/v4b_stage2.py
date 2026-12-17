"""V4-B Stage 2. Score EMA epochs as they arrive, seal val choices, then evaluate navtest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import time

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, immutable_json, read
from env.e2e.v4b_eval import rescore
from env.e2e.v5a_val import NAMES, score_one

CONFIG = Path('configs/e2e/navsim_v4b_road_margin.json')
CFG = read(CONFIG)
TRAIN = Path(CFG['work_dir'])/'train'
ROOT = Path(CFG['eval_dir'])
TEST = ROOT/'navtest'
V4 = Path('eval_results/e2e/navsim_v4_kinematic/navtest')
META = Path('eval_results/e2e/navsim_depth_scorer/navtest_metadata.npz')
DEFAULT = CFG['road_cliff']
METHODS = ['default', 'calibrated']
NVAL, NTEST = 18179, 12146
EQ = np.testing.assert_array_equal


def write_arrays(path, **arrays):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)
    return digest(path)


def verify_choices(c, tokens):
    n = len(tokens)
    EQ(c['tokens'], tokens)
    EQ(c['index'], np.arange(n))
    assert c['poses'].shape == (n, 64, 8, 3) and c['road_m_hat'].shape == (n, 64, 10)
    assert all(np.isfinite(a).all() for a in c.values() if a.dtype.kind == 'f')
    EQ(c['road_M_hat'], c['road_m_hat'].min(-1))
    EQ(c['z_safe'][..., 0], DEFAULT['gamma'] * (c['road_M_hat'] - DEFAULT['m_offset']))
    EQ(c['selected'], c['score'].argmax(1))
    # The model chooses in FP32. Keep its decision when a near tie flips in FP64.
    replay = rescore(c, **DEFAULT, **CFG['energy'])
    rows = np.arange(n)
    gaps = c['score'][rows, c['selected']] - c['score'][rows, replay]
    assert np.max(gaps) < 1e-4, np.max(gaps)
    return int((replay != c['selected']).sum())


def metrics_summary(m):
    assert m.shape[1:] == (7,) and len(m) and np.isfinite(m).all()
    assert m.min() >= 0 and m.max() <= 1 + 1e-12
    expected = m[:, 0]*m[:, 1]*(5*m[:, 2]+5*m[:, 3]+2*m[:, 4])/12
    np.testing.assert_allclose(expected, m[:, 6], atol=1e-12, rtol=0)
    return dict(frames=len(m), metrics=dict(zip(NAMES, m.mean(0).tolist())),
                pdms_zero=int((m[:, 6] == 0).sum()), dac_zero=int((m[:, 1] == 0).sum()))


def evaluate(records, c, choices, reuse=None):
    """Score each distinct (token, candidate) once via the official v1.1 top-1 path."""
    assert choices.ndim == 2 and choices.shape[0] == len(records)
    assert choices.dtype.kind in 'iu' and choices.min() >= 0 and choices.max() < 64
    EQ(c['tokens'], [r['token'] for r in records])
    table = {} if reuse is None else {(i, int(k)): m for i, (k, m) in enumerate(
        zip(c['selected'], reuse, strict=True))}
    needed = [(i, int(k)) for i, row in enumerate(choices) for k in np.unique(row)
              if (i, int(k)) not in table]
    print('v1 new token/candidate pairs', len(needed), flush=True)
    if needed:
        with ProcessPoolExecutor(max_workers=24) as pool:
            for start in range(0, len(needed), 1024):
                batch = needed[start:start+1024]
                jobs = ((records[i], c['poses'][i, k]) for i, k in batch)
                table.update(zip(batch, pool.map(score_one, jobs, chunksize=8), strict=True))
                if start % 4096 == 0:
                    print('scored', start+len(batch), '/', len(needed), flush=True)
    return np.array([[table[i, int(k)] for k in row] for i, row in enumerate(choices)], dtype=float)


def val_preflight():
    from env.e2e.v4a_val import reference
    records, ref = reference()
    assert CFG['metric_index'] == read('configs/e2e/navsim_v4_kinematic.json')['metric_index']
    EQ(ref['tokens'], [r['token'] for r in read(Path(CFG['manifests'])/'val_manifest.json')['records']])
    ids = [0, 1, 5000, 17000]
    actual = np.array([score_one((records[i], ref['poses'][i])) for i in ids])
    np.testing.assert_allclose(actual, ref['metrics'][ids], atol=1e-6, rtol=0)
    print('V4 reference replay passed', metrics_summary(actual), flush=True)
    return records


def wait_training(path):
    while not path.is_file():
        exit_path = TRAIN/'exit_code'
        if exit_path.exists() or not Path('/proc', (TRAIN/'train.pid').read_text().strip()).is_dir():
            if not path.is_file():
                raise RuntimeError(f'Training stopped before {path}')
        time.sleep(20)


def load_epoch(ep, records):
    folder = ROOT/f'epoch_{ep}'
    geo = read(folder/'geometry.json')
    ckpt = TRAIN/f'epoch_{ep}.pth'
    meta = read(ckpt.with_suffix('.json'))
    assert meta['epoch'] == geo['epoch'] == ep and meta['step'] == ep*2660
    assert geo['frames'] == len(records) == NVAL
    assert meta['sha256'] == geo['checkpoint_sha256'] == digest(ckpt)
    assert geo['candidates_sha256'] == digest(folder/'candidates.npz')
    with np.load(folder/'candidates.npz') as f:
        c = dict(f)
    flips = verify_choices(c, [r['token'] for r in records])
    return folder, c, dict(epoch=ep, step=meta['step'], checkpoint_sha256=meta['sha256'],
                           candidates_sha256=geo['candidates_sha256'], fp64_ties=flips,
                           default=DEFAULT, ade=geo['selected_ADE'], min_ade=geo['minADE'])


def validate_epoch(ep, records):
    folder, c, info = load_epoch(ep, records)
    path = folder/'scores.npz'
    if (folder/'metrics.json').exists():
        row = read(folder/'metrics.json')
        assert all(row[k] == v for k, v in info.items()) and digest(path) == row['scores_sha256']
        return row
    sel = c['selected']
    m = evaluate(records, c, sel[:, None])[:, 0]
    row = dict(**info, **metrics_summary(m))
    row['scores_sha256'] = write_arrays(path, tokens=c['tokens'], selected=sel, metrics=m, names=NAMES)
    immutable_json(folder/'metrics.json', row)
    return row


def calibrated_choice(c, params):
    if params == DEFAULT:
        return c['selected']
    return rescore(c, **params, **CFG['energy'])


def calibrate(best, records):
    folder, c, info = load_epoch(best['epoch'], records)
    assert best['checkpoint_sha256'] == info['checkpoint_sha256']
    assert digest(folder/'scores.npz') == best['scores_sha256']
    with np.load(folder/'scores.npz') as f:
        EQ(f['tokens'], c['tokens'])
        EQ(f['selected'], c['selected'])
        reuse = f['metrics']
    grid = CFG['calibration_grid']
    points = [dict(gamma=g, m_offset=m) for g, m in product(grid['gamma'], grid['m_offset'])]
    assert len(points) == 16 and DEFAULT in points
    choices = np.stack([calibrated_choice(c, p) for p in points], axis=1)
    scores = evaluate(records, c, choices, reuse)
    EQ(scores[:, points.index(DEFAULT)], reuse)
    rows = [dict(params=p, **metrics_summary(scores[:, j]), changed=int((choices[:, j] != c['selected']).sum()))
            for j, p in enumerate(points)]
    j = max(range(len(rows)), key=lambda i: (rows[i]['metrics']['PDMS'], points[i] == DEFAULT))
    assert abs(rows[points.index(DEFAULT)]['metrics']['PDMS'] - best['metrics']['PDMS']) < 1e-12
    checksum = write_arrays(ROOT/'grid.npz', tokens=c['tokens'], selected=choices, metrics=scores, names=NAMES)
    immutable_json(ROOT/'calibration.json', dict(split='navtrain-val', best=best, default=DEFAULT,
                   calibrated=points[j], grid=rows, grid_sha256=checksum, config_sha256=digest(CONFIG)))
    print('Locked validation winner', best['epoch'], rows[j], flush=True)


def follow():
    assert CFG['official_epochs'] == CFG['val_epochs'] == list(range(1, 13))
    records = val_preflight()
    curve = []
    for ep in CFG['official_epochs']:
        print('Waiting for EMA validation', ep, flush=True)
        wait_training(ROOT/f'epoch_{ep}/geometry.json')
        row = validate_epoch(ep, records)
        curve.append(row)
        best = max(curve, key=lambda r: r['metrics']['PDMS'])
        link = TRAIN/'best.pth'
        if link.exists() and not link.is_symlink():
            raise FileExistsError(link)
        tmp = TRAIN/'best.pth.tmp'
        if tmp.is_symlink():
            tmp.unlink()
        tmp.symlink_to(f"epoch_{best['epoch']}.pth")
        tmp.replace(link)
        atomic_json(TRAIN/'curve.json', curve)
        atomic_json(TRAIN/'best.json', best)
        print('Epoch complete', row, 'best', best['epoch'], flush=True)
    wait_training(TRAIN/'exit_code')
    assert (TRAIN/'exit_code').read_text().strip() == '0'
    assert read(TRAIN/'completed.json') == dict(epoch=12, updates=31920, ema_updates=31920)
    assert digest(TRAIN/'epoch_8.pth') == curve[7]['checkpoint_sha256']
    assert digest(TRAIN/'best.pth') == best['checkpoint_sha256']
    immutable_json(ROOT/'official_summary.json', dict(curve=curve, best=best, best_epoch=best['epoch']))
    if not (ROOT/'calibration.json').exists():
        calibrate(best, records)
    assert read(ROOT/'calibration.json')['best'] == best


def frozen_selection():
    assert (TRAIN/'exit_code').read_text().strip() == '0'
    assert read(TRAIN/'completed.json') == dict(epoch=12, updates=31920, ema_updates=31920)
    lock = read(ROOT/'calibration.json')
    assert lock['split'] == 'navtrain-val' and lock['config_sha256'] == digest(CONFIG)
    assert lock['default'] == DEFAULT and lock['grid_sha256'] == digest(ROOT/'grid.npz')
    curve = read(TRAIN/'curve.json')
    assert [r['epoch'] for r in curve] == list(range(1, 13))
    assert all(r['frames'] == NVAL and r['default'] == DEFAULT for r in curve)
    assert read(ROOT/'official_summary.json')['curve'] == curve
    assert lock['best'] == max(curve, key=lambda r: r['metrics']['PDMS'])
    assert lock['best']['checkpoint_sha256'] == digest(TRAIN/'best.pth')
    assert lock['calibrated'] == max(lock['grid'], key=lambda r: (
        r['metrics']['PDMS'], r['params'] == DEFAULT))['params']
    return lock


def metadata():
    import yaml
    spec = yaml.safe_load((Path(os.environ['NAVSIM_DEVKIT_ROOT'])/
        'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml').read_text())
    for key in ('_target_', '_convert_'):
        spec.pop(key, None)
    assert digest(META) == read(V4/'epoch_8/lock.json')['metadata_sha256']
    with np.load(META) as f:
        tokens, logs, target = f['tokens'], f['log_names'], f['target']
    assert len(tokens) == len(set(tokens)) == NTEST and set(tokens) == set(spec['tokens'])
    assert len(logs) == NTEST and len(set(logs)) == 136 and set(logs) == set(spec['log_names'])
    for split in ('train', 'val'):
        rows = read(Path(CFG['manifests'])/f'{split}_manifest.json')['records']
        assert set(tokens).isdisjoint(r['token'] for r in rows)
        assert set(logs).isdisjoint(r['log'] for r in rows)
    return tokens, logs, target, spec


def export():
    # torchrun -m prepends the repository to sys.path. Match v4b_train.py's
    # native 5090 overlay before importing the planner or the image adapter.
    import sys
    native = Path(os.environ['V'])/'native'
    assert (native/'mmdet3d/__init__.py').is_file()
    sys.path.insert(0, str(native))
    import torch
    from torch.utils.data import DataLoader
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import SceneLoader
    from env.e2e.v3_test_export import Inputs
    from env.e2e.v4_data import V4Dataset
    from env.e2e.v4b_runtime import setup_5090, build_v4b
    from env.navsim.data import sensor_config

    torch.set_grad_enabled(False)
    device, proof = setup_5090()
    rank = device.index
    assert proof == read(TRAIN/f'device_rank{rank}.json') and proof['world_size'] == 8
    lock = frozen_selection()
    ep = lock['best']['epoch']
    path = TEST/f'rank_{rank}.npz'
    if path.with_suffix('.json').exists():
        info = read(path.with_suffix('.json'))
        assert info['sha256'] == digest(path) and info['calibration'] == digest(ROOT/'calibration.json')
        return
    ck = torch.load(TRAIN/'best.pth', map_location='cpu', weights_only=False)
    assert ck['config'] == CFG and ck['epoch'] == ep and ck['step'] == ck['ema_updates'] == ep*2660
    model = build_v4b(CFG)
    model.load_state_dict(ck['ema'], strict=True)
    del ck
    # Match the frozen EMA used by validate_v4b. Disabling grad recording
    # alone leaves trainable weights eligible for the BF16 autocast cache.
    model.to(device).eval().requires_grad_(False)

    def forward(x):
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=CFG['amp']):
            pred = model({k: v.to(device, non_blocking=True) for k, v in x.items()}, return_details=True)
        data = {k: pred[k].cpu().numpy() for k in ('road_m_hat', 'road_M_hat', 'z_safe', 'z_im',
                'progress', 'jerk_norm', 'score', 'selected', 'fixed', 'log_im')}
        data['poses'] = pred['layers'][-1]['traj_8'].cpu().numpy()
        EQ(data['poses'][np.arange(len(data['selected'])), data['selected']], pred['poses'].cpu().numpy())
        return data

    # Reproduce the first batch on this rank in the original batch shape and order.
    probe = np.arange(rank, 32, 8)
    x, _ = next(iter(DataLoader(V4Dataset(CFG, 'val'), batch_size=4, sampler=probe)))
    actual = forward(x)
    with np.load(ROOT/f'epoch_{ep}/candidates.npz') as ref:
        EQ(actual['selected'], ref['selected'][probe])
        errors = {}
        for k in ('poses', 'road_M_hat', 'z_safe', 'score'):
            expected = ref[k][probe]
            np.testing.assert_allclose(actual[k], expected, rtol=0, atol=1e-5, err_msg=k)
            errors[k] = float(np.abs(actual[k] - expected).max())
    print('EMA replay passed', rank, errors, flush=True)
    tokens, logs, _, spec = metadata()
    data = Path(os.environ['OPENSCENE_DATA_ROOT'])
    scenes = SceneLoader(data/'navsim_logs/test', data/'sensor_blobs/test', SceneFilter(**spec), sensor_config())
    assert set(scenes.tokens) == set(tokens)
    EQ(logs, [scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
    loader = DataLoader(Inputs(scenes, tokens), batch_size=4, sampler=range(rank, NTEST, 8),
                        num_workers=5, pin_memory=True)
    parts = []
    for i, (ids, x) in enumerate(loader):
        parts.append(dict(index=ids.numpy(), tokens=tokens[ids.numpy()], **forward(x)))
        if i % 50 == 0:
            print('export', rank, i, len(loader), flush=True)
    joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    EQ(joined['index'], np.arange(rank, NTEST, 8))
    checksum = write_arrays(path, **joined)
    immutable_json(path.with_suffix('.json'), dict(sha256=checksum, proof=proof,
                   calibration=digest(ROOT/'calibration.json'), replayed=len(probe), replay_max_abs=errors))


def score_test():
    from navsim.common.dataloader import MetricCacheLoader
    lock = frozen_selection()
    tokens, logs, target, _ = metadata()
    parts = []
    for i in range(8):
        path = TEST/f'rank_{i}.npz'
        info = read(path.with_suffix('.json'))
        assert info['calibration'] == digest(ROOT/'calibration.json') and info['sha256'] == digest(path)
        assert info['proof'] == read(TRAIN/f'device_rank{i}.json') and info['replayed'] == 4
        with np.load(path) as f:
            EQ(f['index'], np.arange(i, NTEST, 8))
            parts.append(dict(f))
    order = np.concatenate([p['index'] for p in parts]).argsort()
    c = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    flips = verify_choices(c, tokens)
    sel = np.stack([calibrated_choice(c, lock[k]) for k in METHODS], axis=1)
    poses = c['poses'][np.arange(NTEST)[:, None], sel]
    ade = np.linalg.norm(poses[..., :2]-target[:, None, :, :2].astype(float), axis=-1).mean(-1)
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens)
    assert all(Path(paths[t]).parent.name == t and Path(paths[t]).parents[2].name == l
               for t, l in zip(tokens, logs, strict=True))
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    metrics_summary(np.array([score_one((records[0], poses[0, 0]))]))
    scores = evaluate(records, c, sel)
    v1 = {name: metrics_summary(scores[:, i]) for i, name in enumerate(METHODS)}
    checksum = write_arrays(TEST/'predictions.npz', tokens=tokens, logs=logs, methods=METHODS,
                            poses=poses, ade=ade, pdms=scores[..., 6], selected=sel, metrics=scores, names=NAMES)
    immutable_json(TEST/'frozen.json', dict(methods=METHODS, predictions_sha256=checksum, frames=NTEST,
                   logs=136, calibration=digest(ROOT/'calibration.json'), v1=v1, fp64_ties=flips,
                   changed=int((sel[:, 0] != sel[:, 1]).sum())))
    print('navtest v1', v1, flush=True)


def audited_v2(root, pred, method, j):
    from env.e2e.listwise_cache import identity
    from env.e2e.summarize_navsim_epdms import check_rows, NAMES as names
    from env.e2e.summarize_v4_navtest import load_rows
    protocol = read(root/'protocol.json')
    check, ref = read(root/'verified.json'), read(root/'reference/verified.json')
    assert identity(protocol) == check['binding'] == ref['binding']
    assert digest(root/'predictions.npz') == protocol['predictions']
    assert digest(root/'frozen.json') == protocol['frozen']
    assert check['frames'] == NTEST and check['logs'] == 136
    assert ref['passed'] and len(ref['pairs']) == 4
    path = root/(method+'.csv')
    assert digest(path) == check['results'][method]['sha256']
    rows = load_rows(path, pred['tokens'])
    scores, report, _, _ = check_rows(rows, pred, j)
    assert report['ec_pairs'] == 10040
    replay = ref['reference'][method]
    assert max(replay['max_state_error'], replay['max_raw_error']) < 1e-12
    lookup = {t: i for i, t in enumerate(pred['tokens'])}
    for log, (prev, now) in ref['pairs'].items():
        i = lookup[now]
        assert pred['logs'][i] == log and rows[i]['previous_token'] == prev
        np.testing.assert_allclose(scores[i], [replay['second_frames'][now][k] for k in names],
                                   atol=1e-12, rtol=0)
    return scores


def dac_change(before, after):
    a, b = before[:, 1] == 0, after[:, 1] == 0
    row = dict(before=int(a.sum()), after=int(b.sum()), shared=int((a & b).sum()),
               added=int((~a & b).sum()), recovered=int((a & ~b).sum()), net=int(b.sum()-a.sum()))
    assert row['net'] == row['added'] - row['recovered']
    return row


def summarize():
    import csv
    from env.e2e.v5b_navtest import paired
    lock = frozen_selection()
    frozen = read(TEST/'frozen.json')
    assert frozen['calibration'] == digest(ROOT/'calibration.json')
    assert digest(TEST/'predictions.npz') == frozen['predictions_sha256']
    with np.load(TEST/'predictions.npz') as f:
        pred = dict(f)
    EQ(pred['methods'], METHODS)
    EQ(pred['names'], NAMES)
    EQ(pred['metrics'][..., -1], pred['pdms'])
    assert len(pred['tokens']) == len(set(pred['tokens'])) == NTEST
    assert len(set(pred['logs'])) == 136
    data = {}
    for j, name in enumerate(METHODS):
        data[name] = (pred['metrics'][:, j], audited_v2(TEST, pred, name, j))
    names = list(data)
    scores = {name: dict(PDMS=float(v1[:, -1].mean()), EPDMS=float(v2[:, -1].mean()),
                        v1_dac_zero=int((v1[:, 1] == 0).sum()), v2_dac_zero=int((v2[:, 1] == 0).sum()))
              for name, (v1, v2) in data.items()}
    audit = []
    for i, version in enumerate(('v1', 'v2')):
        src, dest = METHODS
        a, b = data[src][i], data[dest][i]
        audit.append(dict(version=version, baseline=src, method=dest, **dac_change(a, b),
                          score=paired(b[:, -1], a[:, -1], pred['logs'])))
    with (TEST/'dac_audit.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=[k for k in audit[0] if k != 'score'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(audit)
    with (TEST/'dac_frames.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['token', 'log', *[f'{name}_{v}_DAC' for name in names for v in ('v1', 'v2')]])
        writer.writerows(zip(pred['tokens'], pred['logs'], *(m[:, 1] for pair in data.values() for m in pair),
                             strict=True))
    result = dict(frames=NTEST, logs=136, epoch=lock['best']['epoch'], checkpoint=lock['best']['checkpoint_sha256'],
                  default=DEFAULT, calibrated=lock['calibrated'], changed=frozen['changed'],
                  scores=scores, dac_audit=audit, source=digest(__file__))
    atomic_json(TEST/'summary.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    actions = dict(follow=follow, export=export, pdms=score_test, summarize=summarize)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=actions)
    stage = parser.parse_args().stage
    if not __debug__ or (stage != 'export' and os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise RuntimeError('Keep assertions enabled and all scoring CPU-only')
    actions[stage]()
