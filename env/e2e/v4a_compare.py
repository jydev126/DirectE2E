"""Compare V4-A Ep9 against V4 Ep8 on matched frames and reactive scene pairs."""
import argparse
import csv
from pathlib import Path
import numpy as np
from env.e2e.listwise_cache import METRICS, read, digest
from env.e2e.v4a_export import ROOT, METHOD, CK
from env.e2e.v4b_compare import V, H, NAMES, compare, decompose, close, cols, load_rows, EQ
from env.e2e.v4b_plateau_audit import records, pool
from env.e2e.v4b_stage2 import audited_v2, metrics_summary


def paired(table, scope, logs, names, a, b, contribution=False):
    compare(table, scope, np.asarray(logs), names, a, b, 'v4_epoch_8', METHOD, contribution)


def validation(table):
    old = Path('work_dirs/e2e/navsim_v4a/auto/val_probe')
    new = ROOT/'epoch_9'
    assert digest(old/'v4.npz') == read(old/'v1_probe.json')['sha256']
    assert digest(new/'scores.npz') == read(new/'metrics.json')['scores_sha256']
    assert read(new/'metrics.json')['checkpoint_sha256'] == CK
    with np.load(old/'v4.npz') as a, np.load(new/'scores.npz') as b:
        for k in ('tokens', 'logs', 'speed'):
            EQ(a[k], b[k])
        EQ(b['names'], METRICS)
        logs, speed = a['logs'], a['speed']
        assert len(set(a['tokens'])) == 18179 and len(set(logs)) == 214
        bins = np.digitize(speed, [.5, 5., 10., 12.])
        for tag, mask in [('all', speed >= 0), ('lt10', bins < 3), ('ge10', bins >= 3),
                          ('10-12', bins == 3), ('ge12', bins == 4)]:
            paired(table, 'val_'+tag, logs[mask], METRICS, a['metrics'][mask], b['metrics'][mask])


def navtest(table):
    root = ROOT/'navtest'
    base = V/'epdms_epoch_8'
    path = V/'epoch_8/pdms.npz'
    assert digest(path) == read(path.with_suffix('.json'))['sha256']
    assert read(root/'frozen.json')['checkpoint'] == CK
    with np.load(path) as data:
        tokens, logs, v1 = data['tokens'], data['logs'], [data['metrics']]
    assert len(set(tokens)) == 12146 and len(set(logs)) == 136
    meta = load_rows(V/'epoch_8/top1.csv', tokens)
    EQ(logs, [r['log'] for r in meta])
    close(cols(meta, METRICS), v1[0])
    speed = cols(meta, ['speed']).ravel()
    bins = np.digitize(speed, [.5, 5., 10., 12.])
    EQ(np.bincount(np.minimum(bins, 3)), [848, 5149, 5181, 968])
    v2, errors = [], []
    for folder, name in [(base, 'v4_epoch_8'), (root, METHOD)]:
        for k in ('cache', 'source'):
            assert read(folder/'protocol.json')[k] == read(base/'protocol.json')[k]
        assert digest(folder/'predictions.npz') == read(folder/'frozen.json')['predictions_sha256']
        with np.load(folder/'predictions.npz') as data:
            pred = dict(data)
        EQ(pred['tokens'], tokens)
        EQ(pred['logs'], logs)
        EQ(pred['methods'], [name])
        if folder == root:
            EQ(pred['names'], METRICS)
            v1.append(pred['metrics'][:, 0])
        metrics_summary(v1[-1])
        close(v1[-1][:, -1], pred['pdms'][:, 0])
        v2.append(audited_v2(folder, pred, name, 0))
        errors.append(pred['ade'])
    paired(table, 'trajectory', logs, ['ADE_m'], *errors)
    row = table[-1]
    for k in ('delta_pp', 'lo', 'hi'):
        row[k.replace('_pp', '')+'_m'] = row.pop(k)/100
    for scope, names, (a, b) in [('pdms', METRICS, v1), ('epdms', NAMES, v2)]:
        paired(table, scope, logs, names, a, b)
        for i, tag in enumerate(['lt0.5', '0.5-5', '5-10', '10-12', 'ge12', 'ge10', 'lt10']):
            mask = bins == i if i < 5 else (bins >= 3 if tag == 'ge10' else bins < 3)
            paired(table, scope+'_'+tag, logs[mask], names, a[mask], b[mask])
        keys, parts = decompose(a, b, scope == 'pdms')
        paired(table, scope+'_contrib', logs, keys, np.zeros_like(parts), parts, True)
        delta = b[:, -1] - a[:, -1]
        effects = np.column_stack([delta * mask for mask in (
            (a[:, -1] > 0) & (b[:, -1] == 0), (a[:, -1] == 0) & (b[:, -1] > 0),
            (a[:, -1] > 0) & (b[:, -1] > 0))])
        close(effects.sum(1), delta)
        paired(table, scope+'_zeros', logs, ['added', 'recovered', 'both_positive'],
               np.zeros_like(effects), effects, True)

def hard(table):
    root = ROOT/'navhard/full'
    smoke = root.parent/'smoke'
    for key in ('plan', 'cache', 'scope', 'source', 'protocol', 'policy', 'scorer', 'idm'):
        assert read(H/'score_identity.json')[key] == read(root/'score_identity.json')[key]
    assert read(root/'inference_verified.json')['checkpoint'] == CK
    assert read(smoke/'passed.json')['checks']['max_difference'] < 1e-11
    with np.load(smoke/'predictions.npz') as tiny, np.load(root/'predictions.npz') as full:
        for key in ('tokens', 'poses', 'selected'):
            EQ(tiny[key], full[key][:32])
        sample = load_rows(smoke/'tokens.csv', list(tiny['tokens']))
    a, ca, sa = records(H)
    b, cb, sb = records(root)
    assert a.index.equals(b.index) and ca.index.equals(cb.index)
    for k in ('parent', 'stage', 'log_name', 'lateral_m'):
        EQ(a[k], b[k])
    for k in ('log', 'group'):
        EQ(ca[k], cb[k])
    logs = ca.log.to_numpy()
    EQ(logs[::2], logs[1::2])
    EQ(ca.group, np.repeat(np.arange(225), 2))
    assert len(set(logs)) == 76
    close(cols(sample, NAMES), b.loc[[row['token'] for row in sample], list(NAMES)].to_numpy())
    for stage in sa:
        paired(table, stage, logs, NAMES, sa[stage], sb[stage])
    scene = [s['combined'][:, -1].reshape(225, 2).mean(1, keepdims=True) for s in (sa, sb)]
    paired(table, 'scene', logs[::2], ['EPDMS'], *scene)
    second = a.stage.to_numpy() == 2
    assert second.sum() == 5462
    offsets = a.lateral_m.abs().to_numpy()
    x, y = a[list(NAMES)].to_numpy(), b[list(NAMES)].to_numpy()
    for tag, mask in [('equal', second), ('small', second & (offsets < .5)),
                      ('offset', second & (offsets >= .5)), ('mid', second & (offsets >= .5) & (offsets < 1)),
                      ('large', second & (offsets >= 1))]:
        paired(table, 'stage2_'+tag, a.log_name[mask], NAMES, x[mask], y[mask])
    weights = (a.weight+b.weight)/2
    within = pool(b, ca.index, weights) - pool(a, ca.index, weights)
    shift = sb['stage2'] - sa['stage2'] - within
    for tag, data in [('within', within), ('weight', shift)]:
        paired(table, 'stage2_'+tag, logs, NAMES, np.zeros_like(data), data, True)
    keys, diff = decompose(x, y)
    first = diff[~second]*(sa['stage2']+sb['stage2'])[:, -1:]/2
    avg = (sa['stage1']+sb['stage1'])[:, -1:]/2
    later = np.zeros_like(first)
    parent = ca.index.get_indexer(a.parent[second])
    assert (parent >= 0).all()
    np.add.at(later, parent, weights.to_numpy()[second, None]*diff[second])
    later *= avg
    parts = np.column_stack([first, later, shift[:, -1:]*avg])
    close(parts.sum(1), sb['combined'][:, -1]-sa['combined'][:, -1])
    names = [stage+k for stage in ('s1_', 's2_') for k in keys]+['weights']
    paired(table, 'hard_contrib', logs, names, np.zeros_like(parts), parts, True)
    totals = np.column_stack([first.sum(1), later.sum(1), parts[:, -1]])
    paired(table, 'hard_split', logs, ['stage1', 'stage2', 'weights'], np.zeros_like(totals), totals, True)
    # Separate pairs that switch uniform fallback from ordinary reweighting.
    # Keep a common 450-chain denominator so the four effects add up.
    fallback = 2*ca.uniform_fallback.to_numpy(dtype=int) + cb.uniform_fallback.to_numpy(dtype=int)
    tags = ['both_distance', 'only_v4a_uniform', 'only_v4_uniform', 'both_uniform']
    mask = fallback[:, None] == np.arange(4)
    for name, delta in [('combined', parts[:, -1]), ('dac', shift[:, NAMES.index('DAC')])]:
        effects = mask * delta[:, None]
        close(effects.sum(1), delta)
        close(effects[:, -1], 0.)
        paired(table, 'weight_'+name, logs, tags, np.zeros_like(effects), effects, True)
        for row, count in zip(table[-4:], mask.sum(0)):
            row['chains_in_group'] = int(count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--navtest-only', action='store_true')
    args = parser.parse_args()
    table = []
    validation(table)
    navtest(table)
    if not args.navtest_only:
        hard(table)
    path = ROOT/('navtest/paired_v4.csv' if args.navtest_only else 'paired_v4.csv')
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=[*table[0], 'delta_m', 'lo_m', 'hi_m', 'chains_in_group'])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        if row['scope'] in ('pdms', 'epdms', 'scene', 'stage1', 'stage2') and row['metric'] in ('PDMS', 'EPDMS'):
            print(row)

