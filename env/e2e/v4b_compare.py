"""Paired log bootstrap and exact score change accounting, V4-B vs V4."""
import argparse
import csv
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import METRICS, read, digest
from env.e2e.summarize_navsim_epdms import check_rows, NAMES
from env.e2e.summarize_v4_navtest import load_rows

ROOT = Path('eval_results/e2e')
B = ROOT/'navsim_v4b_road_margin'
V = ROOT/'navsim_v4_kinematic/navtest'
H = ROOT/'navsim_navhard_two_stage/full/v4'
METHODS = ['default', 'calibrated']
PAIRS = [('v4', 'default'), ('v4', 'calibrated'), ('default', 'calibrated')]
EQ = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def compare(table, scope, logs, names, a, b, ref, method, contribution=False):
    """Keep each log intact. Ratios use the resampled number of eligible frames."""
    unique, idx = np.unique(logs, return_inverse=True)
    n = len(unique)
    assert a.shape == b.shape == (len(logs), len(names))
    EQ(np.isnan(a), np.isnan(b))
    valid = np.isfinite(a)
    delta = np.nan_to_num(b-a)
    sums = np.zeros((n, len(names)))
    counts = np.zeros_like(sums)
    np.add.at(sums, idx, delta)
    np.add.at(counts, idx, valid)
    ids = np.random.default_rng(0).integers(n, size=(5000, n))
    draw = np.zeros((5000, n))
    np.add.at(draw, (np.arange(5000)[:, None], ids), 1)
    ci = np.quantile((draw@sums)/(draw@counts), [.025, .975], axis=0)*100
    for j, name in enumerate(names):
        x, y = a[valid[:, j], j], b[valid[:, j], j]
        row = dict(scope=scope, ref=ref, method=method, metric=name, n=len(x), logs=n,
                   delta_pp=100*(y-x).mean(), lo=ci[0,j], hi=ci[1,j])
        if not contribution:
            row.update(before=x.mean(), after=y.mean(), zero_before=sum(x == 0), zero_after=sum(y == 0),
                       added=sum((x > 0) & (y == 0)), recovered=sum((x == 0) & (y > 0)))
        table.append(row)


def decompose(a, b, v1=False):
    """Split products symmetrically. Integrate gate gradients along a straight line."""
    gates = 2 if v1 else 4
    names = list(METRICS[:5] if v1 else NAMES[:-1])
    w = np.tile([5., 5., 2.] if v1 else [5., 5., 2., 2., 2.], (len(a), 1))
    if not v1:
        w[np.isnan(a[:, -2]), -1] = 0
    w /= w.sum(1, keepdims=True)
    def factors(x):
        soft = w*np.nan_to_num(x[:, gates:gates+w.shape[1]])
        gate = x[:, :gates].prod(1)
        close(gate * soft.sum(1), x[:, -1])
        return gate, soft
    ga, sa = factors(a)
    gb, sb = factors(b)
    # Integrate along a straight path for the gate product (degree <=3 derivative).
    gate_delta = np.zeros_like(a[:, :gates])
    for t in (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)):
        mix = (1-t)*a[:, :gates]+t*b[:, :gates]
        for j in range(gates):
            gate_delta[:, j] += .5*(b[:, j]-a[:, j])*np.delete(mix, j, axis=1).prod(1)
    close(gate_delta.sum(1), gb-ga)
    parts = np.column_stack([gate_delta*(sa+sb).sum(1)[:, None]/2, (sb-sa)*(ga+gb)[:, None]/2])
    close(parts.sum(1), b[:, -1]-a[:, -1])
    return names, parts


def navtest(table):
    test = B/'navtest'
    base = V/'epdms_epoch_8'
    for key in ['cache', 'source']:
        assert read(test/'protocol.json')[key] == read(base/'protocol.json')[key]
    v1, v2, selected = {}, {}, {}
    with np.load(V/'epoch_8/pdms.npz') as data:
        assert digest(V/'epoch_8/pdms.npz') == read(V/'epoch_8/pdms.json')['sha256']
        v1['v4'] = data['metrics']
        tokens, logs = data['tokens'], data['logs']
    assert len(set(tokens)) == 12146 and len(set(logs)) == 136
    meta = load_rows(V/'epoch_8/top1.csv', tokens)
    EQ(logs, [r['log'] for r in meta])
    close(v1['v4'], cols(meta, METRICS))
    bins = np.digitize(cols(meta, ['speed'])[:, 0], [.5, 5., 10.])
    EQ(np.bincount(bins), [848, 5149, 5181, 968])
    for root in (base, test):
        assert digest(root/'predictions.npz') == read(root/'frozen.json')['predictions_sha256']
        with np.load(root/'predictions.npz') as data:
            EQ(tokens, data['tokens'])
            EQ(logs, data['logs'])
            for j, name in enumerate(data['methods']):
                key = 'v4' if root == base else name
                if root == test:
                    EQ(data['names'], METRICS)
                    v1[key] = data['metrics'][:, j]
                path = root/f'{name}.csv'
                assert digest(path) == read(root/'verified.json')['results'][name]['sha256']
                close(v1[key][:, -1], data['pdms'][:, j])
                rows = load_rows(path, tokens)
                v2[key] = check_rows(rows, data, j)[0]
                selected[key] = data['selected'][:, j]
    changed = selected['default'] != selected['calibrated']
    EQ(v2['default'][~changed, :8], v2['calibrated'][~changed, :8])
    index = dict(zip(tokens, changed))
    prev = np.array([index.get(r['previous_token'], False) for r in rows])
    valid = np.isfinite(v2['default'][:, 8])
    for code, tag in enumerate(['neither', 'now', 'previous', 'both']):
        keep = valid & (2*prev+changed == code)
        compare(table, 'ec_change_'+tag, logs[keep], ['EC'], v2['default'][keep, 8:9],
                v2['calibrated'][keep, 8:9], 'default', 'calibrated')
    for ref, method in PAIRS:
        for scope, data, names in [('pdms', v1, METRICS), ('epdms', v2, NAMES)]:
            a, b = data[ref], data[method]
            compare(table, scope, logs, names, a, b, ref, method)
            for i, label in enumerate(['lt0.5', '0.5-5', '5-10', 'ge10']):
                mask = bins == i
                compare(table, scope+'_'+label, logs[mask], names, a[mask], b[mask], ref, method)
            keys, parts = decompose(a, b, scope == 'pdms')
            compare(table, scope+'_contrib', logs, keys, np.zeros_like(parts), parts, ref, method, True)


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cols(rows, keys):
    return np.array([[float(row[k]) for k in keys] for row in rows])


def hard(table):
    roots = dict(v4=H, **{m: B/'navhard/full'/m for m in METHODS})
    baseline = read(H/'score_identity.json')
    raw, agg, weights, selected = {}, {}, {}, {}
    order = csv_rows(H/'tokens.csv')
    chains = csv_rows(H/'chains.csv')
    parent = {r['parent']: i for i, r in enumerate(chains)}
    logs = np.array([r['log'] for r in chains])
    assert len(parent) == 450 and len(set(logs)) == 76
    EQ(logs[::2], logs[1::2])
    EQ([int(r['group']) for r in chains], np.repeat(np.arange(225), 2))
    second = np.array([r['stage'] == '2' for r in order])
    child = np.array([parent[r['parent']] for r in order])[second]
    offset = np.abs(cols(order, ['lateral_m'])[second, 0])
    EQ([r['token'] for r in order if r['stage'] == '1'], list(parent))
    EQ([r['log_name'] for r in order if r['stage'] == '2'], logs[child])
    assert len(order) == len({r['token'] for r in order}) == 5912 and second.sum() == 5462

    def pool(x):
        out = np.zeros((450, x.shape[1]))
        np.add.at(out, child, x)
        return out

    for model, root in roots.items():
        score = read(root/'score_identity.json')
        for k in ('plan', 'cache', 'scope', 'source', 'protocol', 'policy', 'scorer', 'idm'):
            assert baseline[k] == score[k]
        done = read(root/'passed.json')
        assert done['passed'] and done['valid'] == 5912 and done['pairs'] == 225
        for name, sha in done['hashes'].items():
            assert digest(root/name) == sha
        rows = csv_rows(root/'tokens.csv')
        chain = csv_rows(root/'chains.csv')
        for key in ('token', 'parent', 'stage', 'lateral_m', 'log_name'):
            EQ([r[key] for r in rows], [r[key] for r in order])
        EQ([r['parent'] for r in chain], list(parent))
        raw[model] = x = cols(rows, NAMES)
        weights[model] = w = cols(rows, ['weight'])[second]
        close(pool(w), 1.)
        agg[model] = s = dict(stage1=x[~second], stage2=pool(w*x[second]))
        s['combined'] = s['stage1']*s['stage2']
        for stage, data in s.items():
            close(data, cols(chain, [stage+'_'+k for k in NAMES]))
            close(data.mean(0), [done['scores'][stage][k] for k in NAMES])
        if model != 'v4':
            smoke = root.parents[1]/'smoke'/model
            smoke_rows = csv_rows(smoke/'tokens.csv')
            assert len(smoke_rows) == 32 and read(smoke/'passed.json')['checks']['max_difference'] < 1e-11
            close(cols(smoke_rows, NAMES), cols(load_subset(rows, smoke_rows), NAMES))
            proof = read(root/'inference_verified.json')
            lock = read(B/'calibration.json')
            assert proof['params'] == lock[model] and proof['checkpoint'] == lock['best']['checkpoint_sha256']
            assert proof['sha256'] == score['pred_sha256'] == done['hashes']['predictions.npz']
            with np.load(root/'predictions.npz') as data, np.load(smoke/'predictions.npz') as sample:
                for k in ('tokens', 'poses', 'selected'):
                    EQ(data[k][:32], sample[k])
                choices = dict(zip(data['tokens'], data['selected']))
                selected[model] = np.array([choices[r['token']] for r in rows])

    changed = selected['default'] != selected['calibrated']
    assert changed.sum() == read(roots['calibrated']/'inference_verified.json')['changed']
    close(raw['default'][~changed, :8], raw['calibrated'][~changed, :8])
    for stage, mask in [('stage1', ~second), ('stage2', second)]:
        for state, tag in [(True, 'changed'), (False, 'unchanged')]:
            keep = mask & (changed == state)
            labels = np.array([r['log_name'] for r in order])[keep]
            compare(table, stage+'_'+tag, labels, NAMES, raw['default'][keep],
                    raw['calibrated'][keep], 'default', 'calibrated')

    for ref, method in PAIRS:
        a, b = raw[ref], raw[method]
        sa, sb = agg[ref], agg[method]
        wa, wb = weights[ref], weights[method]
        for stage in sa:
            compare(table, stage, logs, NAMES, sa[stage], sb[stage], ref, method)
        compare(table, 'scene', logs[::2], ['EPDMS'], *[
            s['combined'][:, -1].reshape(225, 2).mean(1, keepdims=True) for s in (sa, sb)], ref, method)
        for tag, mask in [('equal', offset >= 0), ('small', offset < .5), ('offset', offset >= .5),
                          ('mid', (.5 <= offset) & (offset < 1)), ('large', offset >= 1)]:
            compare(table, 'stage2_'+tag, logs[child][mask], NAMES, a[second][mask], b[second][mask], ref, method)
        movement = pool((wb-wa)*(a[second]+b[second])/2)
        within = pool((wb+wa)*(b[second]-a[second])/2)
        close(movement+within, sb['stage2']-sa['stage2'])
        for tag, data in [('weight', movement), ('within', within)]:
            compare(table, 'stage2_'+tag, logs, NAMES, np.zeros_like(data), data, ref, method, True)
        keys, diff = decompose(a, b)
        first = diff[~second]*(sa['stage2']+sb['stage2'])[:, -1:]/2
        avg = (sa['stage1']+sb['stage1'])[:, -1:]/2
        later = pool((wa+wb)*diff[second]/2)*avg
        shift = movement[:, -1:]*avg
        parts = np.column_stack([first, later, shift])
        close(parts.sum(1), sb['combined'][:, -1]-sa['combined'][:, -1])
        names = [stage+k for stage in ('s1_', 's2_') for k in keys]+['weights']
        compare(table, 'hard_contrib', logs, names, np.zeros_like(parts), parts, ref, method, True)
        totals = np.column_stack([first.sum(1), later.sum(1), shift])
        compare(table, 'hard_split', logs, ['stage1', 'stage2', 'weights'], np.zeros_like(totals),
                totals, ref, method, True)


def load_subset(rows, subset):
    by_token = {r['token']: r for r in rows}
    return [by_token[r['token']] for r in subset]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--navtest-only', action='store_true')
    args = parser.parse_args()
    table = []
    navtest(table)
    if not args.navtest_only:
        hard(table)
    dest = B/('navtest/paired_v4.csv' if args.navtest_only else 'paired_v4.csv')
    with dest.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(dest, len(table))
