"""Persist the exact static unittest result for the automatic release audit."""
import argparse
from pathlib import Path
import time
import unittest

from env.e2e.listwise_cache import atomic_json, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tests = ['env.tests.test_navsim_listwise_scorer', 'env.tests.test_navsim_listwise_cache']
    suite = unittest.defaultTestLoader.loadTestsFromNames(tests)
    start = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json(args.out, dict(passed=result.wasSuccessful(), tests=result.testsRun,
        failures=[str(x[0]) for x in result.failures], errors=[str(x[0]) for x in result.errors],
        skipped=[str(x[0]) for x in result.skipped], seconds=time.perf_counter() - start,
        test_sha256={s.replace('.', '/') + '.py': digest(s.replace('.', '/') + '.py') for s in tests}))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    main()
