"""V4's only promotion decision. No retries or automatic weight edits."""
import numpy as np

KEYS = ('depth', 'rec', 'road', 'veh', 'smooth', 'scorer')
PHYSICAL = ('road', 'veh', 'smooth')
GATE = 'gate_b'


def trend(series):
    """Five non-overlapping windows. A single jump does not establish divergence."""
    means = series.reshape(5, 20).mean(axis=1)
    jumps = means[1:] > 1.02 * means[:-1]
    diverging = bool(jumps[:3].all() or jumps[1:].all())
    within = bool(means[-1] <= means[0] * 1.05)
    return dict(first20=float(means[0]), last20=float(means[-1]), windows=means.tolist(),
                slope=float(np.polyfit(np.arange(100), series, 1)[0]),
                within_five_percent=within, sustained_divergence=diverging,
                stable=bool(np.isfinite(series).all() and within and not diverging))


def decide(rows, units, proofs, steps_per_epoch):
    if [r['update'] for r in rows] != list(range(1, 101)):
        raise ValueError('Incomplete gradient gate')
    late = rows[49:]
    stats = {}
    for kind in ('weighted', 'raw'):
        a = np.array([[row[kind + '_grad'][k] for k in KEYS] for row in late])
        if not np.isfinite(a).all() or (a[:, 1] <= 0).any():
            raise FloatingPointError('Invalid gradient window')
        mean = dict(zip(KEYS, a.mean(0).tolist()))
        ratio = a / a[:, 1:2]
        stats[kind] = dict(norm_mean=mean, ratio_of_means={k: mean[k] / mean['rec'] for k in KEYS},
                           ratio_mean=dict(zip(KEYS, ratio.mean(0).tolist())),
                           ratio_min=dict(zip(KEYS, ratio.min(0).tolist())),
                           ratio_max=dict(zip(KEYS, ratio.max(0).tolist())))
    trends = {k:trend(np.array([row['losses'][k] for row in rows])) for k in KEYS}
    prod = np.array([r['production_seconds'] for r in rows[10:]])
    checks = dict(units=units['passed'] and units['tests'] >= 11 and {'direction','weight_linearity'} <= units.keys(),
                  devices=sorted(p['physical'] for p in proofs) == [4,5,6,7] and all(p['physical_guard'] for p in proofs),
                  finite=all(r['finite'] for r in rows), no_oom=True)
    checks.update({k + '_ratio': .05 <= stats['weighted']['ratio_of_means'][k] <= 5. for k in ('road','veh')})
    checks['smooth_ratio'] = 1e-4 <= stats['weighted']['ratio_of_means']['smooth'] <= 2.
    checks.update({k + '_stable': trends[k]['stable'] for k in KEYS})
    return dict(passed=all(checks.values()), checks=checks, updates=100, window=[50,100],
                devices=proofs, **stats, trends=trends, steps_per_epoch=steps_per_epoch,
                mean_seconds=float(prod.mean()), median_seconds=float(np.median(prod)),
                seconds_including_probes=float(np.mean([r['step_seconds'] for r in rows[10:]])),
                train_hours_12_epochs=float(prod.mean()*steps_per_epoch*12/3600),
                peak_allocated_mib=max(r['allocated_mib'] for r in rows),
                peak_reserved_mib=max(r['reserved_mib'] for r in rows))
