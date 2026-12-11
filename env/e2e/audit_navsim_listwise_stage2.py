"""Fail-closed Stage 2 delivery and explicit user-authorized Stage 3 release."""
import argparse
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import atomic_json, digest, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/e2e/navsim_depth_listwise_scorer.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    files = {name: root / (name + '.json') for name in ('static_gate', 'dynamic_gate', 'training_gate', 'val_baselines', 'run', 'completed')}
    data = {k: read(p) for k, p in files.items() if p.exists()}
    missing = [k for k in files if k not in data]
    gates = dict(complete_evidence=not missing)
    if 'static_gate' in data:
        gates['static_tests'] = data['static_gate']['passed'] and not data['static_gate']['skipped']
        gates['test_source_unchanged'] = all(digest(p) == sha for p, sha in data['static_gate']['test_sha256'].items())
    if 'dynamic_gate' in data:
        gates['dynamic_tests'] = data['dynamic_gate']['passed']
    if 'training_gate' in data:
        g = data['training_gate']
        gates['100_updates'] = g['updates'] == 100 and g['global_batch'] == 32 and g['physical_gpus'] == [4, 5, 6, 7]
        gates['training_finite_no_oom'] = g['finite'] and g['no_oom']
        gates['rank_sub_ratio'] = g['rank_ratio_passed']
        gates['loss_trends'] = g['loss_trends_passed']
        allowed = {f'/dev/alixpu_ppu{i}' for i in (4, 5, 6, 7)}
        gates['all_rank_frozen_and_devices'] = len(g['ranks']) == 4 and all(
            r['frozen_bit_exact'] and bool(r['actual_device_nodes']) and set(r['actual_device_nodes']) <= allowed for r in g['ranks'])
    if 'run' in data:
        run = data['run']
        gates['config_unchanged'] = run['config_sha256'] == digest(args.config)
        gates['runtime_source_unchanged'] = all(digest(p) == sha for p, sha in run['source_sha256'].items())
    if 'val_baselines' in data:
        val = data['val_baselines']
        gates['full_val_coverage'] = val['samples'] == 18179 and val['logs'] == 214
        gates['native_original_matches_stage1'] = abs(val['native_original']['means']['PDMS'] - .869410195229136) < 1e-12
        gates['full_val_dual_baselines_finite'] = all(
            val[k]['samples'] == 18179 and np.isfinite(list(val[k]['means'].values())).all()
            for k in ('native_original', 'native_ddc0_imi003'))
        gates['val_checkpoint_matches_gate'] = val['checkpoint_sha256'] == digest(root / 'final.pth')
    report = dict(passed=all(gates.values()), gates=gates, missing_evidence=missing,
        config_sha256=digest(args.config), source_sha256=data.get('run', {}).get('source_sha256', {}),
        evidence_sha256={k: digest(p) for k, p in files.items() if p.exists()},
        user_authorization='Auto-start 8 epochs + full-val EMA checkpoint selection + single full-navtest final evaluation only if all Stage 2 gates pass')
    if 'training_gate' in data and 'val_baselines' in data:
        train = data['training_gate']['train_epoch_seconds_estimate']
        val = data['val_baselines']['full_val_scorer_only_seconds_estimate']
        report['timing_estimates_seconds'] = dict(train_epoch=train, val_epoch=val,
            eight_epochs_train_and_val=8 * (train + val),
            scope='steady train without per-loss gradient diagnostics; excludes startup/checkpoint I/O and final navtest')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    print(report, flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
