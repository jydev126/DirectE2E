"""CPU-only audit of frozen navtest V5-C and V4 selections and candidate sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import METRICS, atomic_json, digest, identity, read

BASE = Path('eval_results/e2e')
V4 = BASE / 'navsim_v4_kinematic/navtest/epoch_8'
V5 = BASE / 'navsim_v5c_scratch/navtest'
OUT = V5 / 'road_audit'
N = 12146
ROWS = np.arange(N)
EQ = np.testing.assert_array_equal


def load_v4():
    info = read(V4 / 'pdms.json')
    assert digest(V4 / 'pdms.npz') == info['sha256']
    assert digest(V4 / 'lock.json') == info['lock']
    assert read(V4 / 'lock.json')['sha256'] == read('configs/e2e/navsim_v5c_latent.json')['v4_ema_sha256']
    with np.load(V4 / 'pdms.npz') as d:
        data = dict(d)
    data['road'] = np.empty((N, 64), np.float32)
    data['poses64'] = np.empty((N, 64, 8, 3), np.float32)
    hashes = []
    for rank in range(4):
        path = V4 / f'rank_{rank}.npz'
        hashes.append(digest(path))
        assert hashes[-1] == read(V4 / f'done_{rank}.json')['sha256']
        with np.load(path) as shard:
            idx = shard['index']
            EQ(idx, ROWS[rank::4])
            EQ(shard['tokens'], data['tokens'][idx])
            EQ(shard['log_names'], data['logs'][idx])
            EQ(shard['selected'], data['selected'][idx])
            data['road'][idx] = shard['z_safe'][..., 0]
            data['poses64'][idx] = shard['poses64']
    return data, dict(shards=hashes, pdms=info['sha256'], scorer=digest('env/navsim/eval_all64_pdms.py'),
                      cache=read(V5 / 'oracle/official.json')['binding']['metric_cache'])


def score_v4(workers):
    from navsim.common.dataloader import MetricCacheLoader
    from env.e2e.v5b_val import all64_job
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    data, binding = load_v4()
    tokens, sel = data['tokens'], data['selected']
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(paths) == set(tokens) and len(paths) == N
    records = [dict(token=t, path=str(paths[t]), sha256=digest(paths[t])) for t in tokens]
    assert identity(records) == binding['cache']
    print('Matched V5-C metric cache', flush=True)
    metrics = np.empty((N, 64, 7), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        start = 0
        for end in [4, *range(512, N, 512), N]:
            jobs = zip(records[start:end], data['poses64'][start:end], strict=True)
            metrics[start:end] = np.stack(list(pool.map(all64_job, jobs, chunksize=1 if start == 0 else 4)))
            idx = ROWS[start:end]
            err = abs(metrics[idx, sel[idx]] - data['metrics'][idx]).max()
            print(end, 'max selected error', err, flush=True)
            assert err < 1e-6
            start = end
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'v4_official.npz'
    with dest.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f, tokens=tokens, selected=sel, metrics=metrics, names=METRICS)
    dest.with_suffix('.part').replace(dest)
    atomic_json(dest.with_suffix('.json'), dict(binding=binding, sha256=digest(dest)))


def inputs():
    from env.e2e.summarize_navsim_epdms import check_rows
    from env.e2e.summarize_v4_navtest import load_rows
    from env.e2e.v5b_navtest import verified
    old, binding = load_v4()
    outputs = []
    protocols = []
    for root, method, path in [(V4.parent / 'epdms_epoch_8', 'v4_epoch_8', OUT / 'v4_official.npz'),
                               (V5, 'v5c_best', V5 / 'oracle/official.npz')]:
        pred, _, protocol = verified(root, method)
        protocols.append(protocol)
        rows = load_rows(root / (method + '.csv'), old['tokens'])
        v2, _, _, _ = check_rows(rows, pred, 0)
        EQ(old['tokens'], pred['tokens'])
        EQ(old['logs'], pred['logs'])
        sel = pred['selected'][:, 0]
        info = read(path.with_suffix('.json'))
        assert digest(path) == info['sha256']
        if root == V5:
            assert info['binding']['lock'] == read(V5 / 'lock.json') == read(V5 / 'frozen.json')['lock']
            road = pred['z_safe'][..., 0]
            top = pred['metrics']
        else:
            assert info['binding'] == binding
            EQ(old['selected'], sel)
            EQ(old['poses64'][ROWS, sel], pred['poses'][:, 0])
            road, top = old['road'], old['metrics']
        with np.load(path) as f:
            EQ(f['tokens'], old['tokens'])
            EQ(f['selected'], sel)
            EQ(f['names'], METRICS)
            metrics = f['metrics']
        assert metrics.shape == (N, 64, 7) and np.isfinite(metrics).all()
        assert road.shape == (N, 64) and np.isfinite(road).all()
        assert np.isin(metrics[..., 1], [0, 1]).all()
        np.testing.assert_allclose(top[:, -1], pred['pdms'][:, 0], atol=1e-12, rtol=0)
        err = float(abs(metrics[ROWS, sel] - top).max())
        assert err < 1e-6
        EQ(v2[:, 1], top[:, 1])
        outputs.append(dict(v2=v2, sel=sel, road=road.astype(float), good=metrics[..., 1] == 1,
                            high_quality=metrics[..., -1] >= .9,
                            oracle=metrics[..., -1].max(1).astype(float), max_error=err))
    for k in ('source', 'cache'):
        assert protocols[0][k] == protocols[1][k]
    return old['tokens'], old['logs'], outputs


def group(v2):
    nc, dac, ddc, tlc = v2[:, :4].T
    label = np.select([v2[:, -1] > 0, nc < 1, dac < 1, ddc == 0, tlc == 0],
                      ['positive', 'NC', 'DAC', 'DDC', 'TLC'], 'unknown')
    assert 'unknown' not in label
    return label


def frame_auc(z, good):
    # Within each scene compare every compliant trajectory with every noncompliant one.
    auc = np.full(len(z), np.nan)
    mixed = good.any(1) & ~good.all(1)
    x, y = z[mixed], good[mixed]
    pairs = y[:, :, None] & ~y[:, None, :]
    margin = x[:, :, None] - x[:, None, :]
    wins = (margin > 0) + .5 * (margin == 0)
    auc[mixed] = (pairs * wins).sum((1, 2)) / pairs.sum((1, 2))
    return auc


def pooled_auc(z, good, ids, weights):
    # Count wins by (positive log, negative log) once. Bootstrap both axes together.
    n = weights.shape[1]
    negative = z[~good]
    neg_ids = np.broadcast_to(ids[:, None], good.shape)[~good]
    wins = np.zeros((n, n))
    for i in range(n):
        positive = np.sort(z[good & (ids[:, None] == i)])
        lower = positive.searchsorted(negative, 'left')
        upper = positive.searchsorted(negative, 'right')
        wins[i] = np.bincount(neg_ids, len(positive) - .5 * (lower + upper), minlength=n)
    pos = np.bincount(ids, good.sum(1), minlength=n)
    neg = np.bincount(neg_ids, minlength=n)
    return ((weights @ wins) * weights).sum(1) / ((weights @ pos) * (weights @ neg))


def paired(samples):
    a, b = samples
    delta = b - a
    return dict(v4=float(a[0]), v5c=float(b[0]), delta=float(delta[0]),
                ci95=np.quantile(delta[1:], [.025, .975]).tolist())


def audit():
    tokens, logs, models = inputs()
    unique, ids = np.unique(logs, return_inverse=True)
    ids = ids.ravel()
    assert len(unique) == 136 and len(set(tokens)) == N
    n = len(unique)
    draws = np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=10000)
    weights = np.vstack([np.ones(n), draws])

    def total(x):
        return weights @ np.bincount(ids, x, minlength=n)

    def average(key, mask):
        denominator = total(mask)
        return paired([total(np.where(mask, d[key], 0)) / denominator for d in models])

    for d in models:
        d['group'] = group(d['v2'])
        d['prob'] = 1 / (1 + np.exp(-d['road']))
        d['auc'] = frame_auc(d['road'], d['good'])
        d['choice'] = d['prob'][ROWS, d['sel']]
        d['best_good'] = np.where(d['good'], d['prob'], -np.inf).max(1)
        d['best_quality'] = np.where(d['high_quality'], d['prob'], -np.inf).max(1)
    a, b = models
    z4, z5 = (d['group'] != 'positive' for d in models)
    exclusive = z5 & ~z4
    reverse = z4 & ~z5
    result = dict(frames=N, logs=n, bootstrap=len(draws), seed=0, source=digest(__file__),
                  max_selected_errors=[d['max_error'] for d in models], shared=int((z4 & z5).sum()),
                  v4_zero=int(z4.sum()), v5c_zero=int(z5.sum()))
    for key, d, mask in [('v5c_only', b, exclusive), ('v4_only', a, reverse)]:
        x = d['v2'][mask]
        result[key] = dict(n=len(x), categories={k: int((d['group'][mask] == k).sum())
                                                 for k in ('DAC', 'NC', 'DDC', 'TLC')},
                           nc_and_dac=int(((x[:, 0] < 1) & (x[:, 1] < 1)).sum()),
                           nc_half=int((x[:, 0] == .5).sum()),
                           dac_alone=int((x[:, :4] == [1, 0, 1, 1]).all(1).sum()))
    result['oracle'] = {}
    for key, mask in [('all', np.ones(N, bool)), ('v5c_only', exclusive), ('v4_only', reverse),
                      ('dac', exclusive & (b['group'] == 'DAC')), ('nc', exclusive & (b['group'] == 'NC')),
                      ('other', exclusive & np.isin(b['group'], ['DDC', 'TLC']))]:
        result['oracle'][key] = dict(n=int(mask.sum()), **average('oracle', mask),
                                     zeros=[int((d['oracle'][mask] == 0).sum()) for d in models],
                                     ge90=[int((d['oracle'][mask] >= .9).sum()) for d in models])
    mixed = np.isfinite(a['auc']) & np.isfinite(b['auc'])
    result['road'] = dict(candidates=N*64, bad=[int((~d['good']).sum()) for d in models],
                          auroc=paired([pooled_auc(d['road'], d['good'], ids, weights) for d in models]),
                          common_mixed_frames=int(mixed.sum()), within_frame=average('auc', mixed))
    for t in (.5, .8, .9, .95, .99):
        row = {}
        for name, good in [('fpr', False), ('tpr', True)]:
            masks = [d['good'] == good for d in models]
            hits = [(d['prob'] >= t) & m for d, m in zip(models, masks)]
            row[name] = dict(counts=[int(h.sum()) for h in hits],
                             **paired([total(h.sum(1)) / total(m.sum(1)) for h, m in zip(hits, masks)]))
        result['road'][str(t)] = row
    for name, d, mask in [('v4', a, reverse), ('v5c', b, exclusive)]:
        dac = mask & (d['group'] == 'DAC')
        failed = ~d['good'][ROWS, d['sel']]
        result[name + '_selected_dac'] = dict(n=int(failed.sum()), ge90=int((d['choice'][failed] >= .9).sum()))
        result[name + '_dac'] = dict(n=int(dac.sum()), has_good=int(d['good'][dac].any(1).sum()),
                                      ge90=int((d['choice'][dac] >= .9).sum()),
                                      good_higher=int((d['best_good'][dac] > d['choice'][dac]).sum()),
                                      quality_higher=int((d['best_quality'][dac] > d['choice'][dac]).sum()),
                                      good_tied=int((d['best_good'][dac] == d['choice'][dac]).sum()))
    with (OUT / 'zero_frames.csv').open('w') as f:
        writer = csv.writer(f)
        keys = ['group', 'NC', 'DAC', 'DDC', 'TLC', 'EPDMS', 'selected', 'road', 'n_compliant',
                'max_road_compliant', 'max_road_pdms_ge90', 'oracle_pdms']
        writer.writerow(['token', 'log'] + [v + '_' + k for v in ('v4', 'v5c') for k in keys] + ['delta_oracle'])
        for i in np.flatnonzero(z4 | z5):
            row = [tokens[i], logs[i]]
            for d in models:
                best = [d[k][i] if np.isfinite(d[k][i]) else '' for k in ('best_good', 'best_quality')]
                row.extend([d['group'][i], *d['v2'][i, :4], d['v2'][i, -1], d['sel'][i], d['choice'][i],
                            d['good'][i].sum(), *best, d['oracle'][i]])
            writer.writerow(row + [b['oracle'][i] - a['oracle'][i]])
    atomic_json(OUT / 'summary.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-v4', action='store_true', help='Build missing V4 table from frozen trajectories')
    parser.add_argument('--workers', type=int, default=36)
    args = parser.parse_args()
    if args.score_v4:
        if (OUT / 'v4_official.npz').exists():
            raise FileExistsError('Use the existing V4 table by omitting --score-v4')
        score_v4(args.workers)
    audit()
