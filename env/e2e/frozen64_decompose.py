"""Account for E1 score changes at the final v2 multiplicative gate, after all choices."""
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import atomic_json

OUT = Path('eval_results/e2e/frozen64')


def decompose(values, lambdas, logs):
    groups, indices = np.unique(logs, return_inverse=True)
    n = len(groups)
    draws = np.random.default_rng(0).multinomial(n, np.ones(n)/n, size=10000)
    den = draws @ np.bincount(indices)
    ref = values[0]
    result = []
    for v, lam in zip(values, lambdas):
        valid = np.isfinite(ref[:, 8])
        np.testing.assert_array_equal(np.isfinite(v[:, 8]), valid)
        # Final-gate convention: change non-EC terms first, then switch EC at fixed new gate.
        base_ec = np.nan_to_num(ref[:, 8])
        gate = v[:, :4].prod(1)
        hybrid = gate * (v[:, 4:8] @ [5, 5, 2, 2] + 2 * base_ec) / (14 + 2 * valid)
        ec = gate * (np.nan_to_num(v[:, 8]) - base_ec) / 8
        other = hybrid - ref[:, 9]
        delta = v[:, 9] - ref[:, 9]
        np.testing.assert_allclose(ec + other, delta, rtol=0, atol=1e-12)
        zero = (v[:, 9] == 0).astype(float) - (ref[:, 9] == 0)
        row = {'lambda': float(lam)}
        for label, x in dict(delta=delta, ec=ec, other=other, zero=zero).items():
            sample = draws @ np.bincount(indices, x) / den
            row[label] = dict(mean=float(x.mean()), ci95=np.quantile(sample, [.025, .975]).tolist())
        result.append(row)
    return result


if __name__ == '__main__':
    with np.load(OUT/'policies.npz') as data:
        assert list(data['metrics']) == 'NC DAC DDC TLC EP TTC LK HC EC EPDMS'.split()
        results = {name: decompose(v, data['lambdas'], data['logs'])
                   for name, v in zip(['V4', 'V5-C'], data['v2'], strict=True)}
    atomic_json(OUT/'decomposition.json', results)
