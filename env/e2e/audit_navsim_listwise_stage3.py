"""Independent read-only delivery audit; never runs model inference or simulation."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import log_expit, logsumexp

from env.e2e.listwise_cache import (METRICS, atomic_json, binding, chunks, digest,
                                   load_shard, manifest, read)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def means(metrics, indices):
    return metrics[np.arange(len(metrics)), indices].astype(np.float64).mean(0)


def check_means(expected, recorded, scope, tolerance=1e-12):
    actual = np.array([recorded[k] for k in METRICS])
    error = float(np.abs(expected - actual).max())
    require(np.isfinite(actual).all() and error < tolerance, f'{scope} metric mismatch: {error}')
    return error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('work_dirs/e2e/navsim_depth_listwise_scorer'))
    parser.add_argument('--test', type=Path, default=Path('eval_results/e2e/navsim_depth_listwise_scorer/navtest'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, test = args.root, args.test
    train = root / 'stage3_train'
    release = read(root / 'stage2_gate/release.json')
    config_path = Path('configs/e2e/navsim_depth_listwise_scorer.json')
    config = read(config_path)
    require(release['passed'] and digest(config_path) == release['config_sha256'], 'Stage 2 release/config invalid')
    for filename, sha in release['source_sha256'].items():
        require(digest(filename) == sha, f'Runtime source drift: {filename}')
    completed, best = read(train / 'completed.json'), read(train / 'best.json')
    require(read(train / 'pipeline_status.json')['status'] == 'complete', 'Pipeline is not complete')
    require(completed['stage'] == 'train' and completed['updates'] == 21272, 'Incomplete eight epochs')
    require(completed['source_sha256'] == release['source_sha256'], 'Training did not use gated source')
    allowed = {f'/dev/alixpu_ppu{i}' for i in (4, 5, 6, 7)}
    for rank in completed['ranks']:
        require(rank['frozen_bit_exact'] and rank['frozen_sha256_before'] == rank['frozen_sha256_after'], 'Frozen state drift')
        require(set(rank['actual_device_nodes']) <= allowed and bool(rank['actual_device_nodes']), 'Device violation')
    require(len(completed['ranks']) == 4, 'Incomplete ranks')
    vm_path = root / 'manifests_v3/val_manifest.json'
    vm = manifest(vm_path)
    tm = manifest(root / 'manifests_v3/train_manifest.json', verify_sources=False)
    require(digest(vm_path) == config['val_manifest_sha256'], 'Val manifest drift')
    require(digest(root / 'manifests_v3/train_manifest.json') == config['train_manifest_sha256'], 'Train manifest drift')
    val_tokens = np.array([r['token'] for r in vm['records']])
    val_logs = {r['log'] for r in vm['records']}
    train_tokens = {r['token'] for r in tm['records']}
    train_logs = {r['log'] for r in tm['records']}
    require(not train_tokens & set(val_tokens) and not train_logs & val_logs, 'Train/val leakage')
    metrics_parts = []
    for sid, records in enumerate(chunks(vm['records'], vm['shard_size'])):
        raw = root / 'raw/val' / f'shard_{sid:05d}.npz'
        scored = root / 'all64/val' / f'shard_{sid:05d}.npz'
        b = dict(binding(vm_path), raw_sha256=digest(raw))
        payload = load_shard(scored, b, [r['token'] for r in records], scored=True)
        require(payload is not None, 'Missing val scored shard')
        metrics_parts.append(payload['metrics'])
    val_metrics = np.concatenate(metrics_parts)
    val_results, val_errors = [], []
    baselines = read(root / 'stage2_gate/val_baselines.json')
    require(digest(root / 'stage2_gate/val_baselines.json') == release['evidence_sha256']['val_baselines'], 'Val reference drift')
    for epoch in range(1, 9):
        result = read(train / f'val_epoch_{epoch}.json')
        saved = np.load(train / f'val_epoch_{epoch}.npz')
        require(np.array_equal(saved['tokens'], val_tokens), f'Val token order/coverage: epoch {epoch}')
        require(np.array_equal(saved['indices'], np.arange(18179)), 'Val indices missing/duplicate')
        require(result['samples'] == 18179 and result['logs'] == 214 and result['weights'] == 'ema', 'Val scope/weights invalid')
        require(result['update'] == epoch * 2659, 'Val/update boundary invalid')
        selected = saved['selected']
        require(np.issubdtype(selected.dtype, np.integer) and ((selected >= 0) & (selected < 64)).all(), 'Val choice invalid')
        val_errors.append(check_means(means(val_metrics, selected), result['scorer']['means'], f'val epoch {epoch}'))
        for name in ('native_original', 'native_ddc0_imi003'):
            require(result[name] == baselines[name], f'Per-epoch reference drift: {name}')
        val_results.append(result)
    val_pdms = [v['scorer']['means']['PDMS'] for v in val_results]
    require(best['epoch'] == int(np.argmax(val_pdms)) + 1 and best['val_ema_PDMS'] == max(val_pdms), 'Val-only best selection invalid')
    import torch
    ck = torch.load(train / 'best_ema.pth', map_location='cpu', weights_only=True)
    epoch_ck = torch.load(train / f'epoch_{best["epoch"]}.pth', map_location='cpu', weights_only=True)
    require(ck['config'] == config and ck['epoch'] == best['epoch'], 'Best checkpoint identity invalid')
    require(ck['update'] == ck['ema_updates'] == best['update'] == best['epoch'] * 2659, 'Best EMA update counter invalid')
    require(all(torch.equal(v, epoch_ck['ema'][k]) for k, v in ck['ema'].items()), 'Best EMA differs from selected epoch')
    require(all(torch.isfinite(v).all() for v in ck['ema'].values()), 'Nonfinite EMA state')
    del ck, epoch_ck
    lock = read(test / 'frozen_before_test.json')
    require(lock['checkpoint_sha256'] == digest(train / 'best_ema.pth'), 'Checkpoint changed after test lock')
    require(lock['best_epoch'] == best['epoch'] and lock['source_sha256'] == digest('env/e2e/evaluate_navsim_listwise_test.py'), 'Test lock/source drift')
    table_path = Path('eval_results/e2e/navsim_depth_scorer/depth_all64.npz')
    require(digest(table_path) == lock['table_sha256'], 'Historical canonical test table drift')
    table = np.load(table_path)
    saved = np.load(test / 'choices.npz')
    tokens, logs = saved['tokens'], saved['log_names']
    require(np.array_equal(tokens, table['tokens']) and len(tokens) == len(set(tokens)) == 12146, 'Navtest coverage/order invalid')
    require(len(set(logs)) == 136 and not set(tokens) & (train_tokens | set(val_tokens)), 'Navtest token leakage')
    require(not set(logs) & (train_logs | val_logs), 'Navtest log leakage')
    require(np.array_equal(saved['indices'], np.arange(12146)), 'Navtest rank merge invalid')
    selected = saved['selected']
    require(np.array_equal(selected, saved['score'].argmax(-1)), 'Selection differs from actual shared S')
    for k, shape in [('z_sub', (12146,64,5)), ('z_im', (12146,64)), ('score', (12146,64))]:
        require(saved[k].shape == shape and np.isfinite(saved[k]).all(), f'Invalid {k}')
    logq = log_expit(saved['z_sub'].astype(float))
    log_im = saved['z_im'].astype(float) - logsumexp(saved['z_im'].astype(float), axis=-1, keepdims=True)
    reference_score = logq[...,0] + logq[...,1] + logsumexp(logq[...,2:5] + np.log([5.,5.,2.]), axis=-1) - np.log(12.) + .01 * log_im
    score_error = float(np.abs(reference_score - saved['score']).max())
    score_regret = float((reference_score.max(-1) - reference_score[np.arange(12146), selected]).max())
    require(score_error < 1e-5 and score_regret < 1e-5, 'Independent S formula mismatch')
    expected = table['metrics'][np.arange(12146), selected].astype(float)
    result = read(test / 'results.json')
    test_mean_error = check_means(expected.mean(0), result['scorer']['means'], 'navtest')
    from env.e2e.navsim_scorer_experiments import FIELDS
    with (test / 'official/navtest.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == 12147 and csv_rows[-1]['token'] == 'average', 'Official CSV incomplete')
    require([r['token'] for r in csv_rows[:-1]] == tokens.tolist(), 'Official CSV token/order mismatch')
    require(all(r['valid'] == 'True' for r in csv_rows), 'Invalid official frame')
    actual = np.array([[float(r[k]) for k in FIELDS] for r in csv_rows[:-1]])
    official_error = float(np.abs(actual - expected).max())
    require(np.isfinite(actual).all() and official_error < 1e-6, 'Official score/cache mismatch')
    require(np.max(np.abs(actual.mean(0) - [float(csv_rows[-1][k]) for k in FIELDS])) < 1e-12, 'Official average row mismatch')
    official_poses = np.load(test / 'official/selected_trajectories.npz')
    require(np.array_equal(official_poses['tokens'], tokens) and np.array_equal(official_poses['selected'], selected), 'Official selection mismatch')
    require(np.array_equal(official_poses['poses'], table['poses64'][np.arange(12146), selected]), 'Canonical trajectory changed')
    for rank in range(4):
        proof = read(test / f'device_rank{rank}.json')
        require(proof['physical_guard'] and set(proof['actual_device_nodes']) <= allowed, 'Test device guard failed')
    iterations = [json.loads(line) for line in (train / 'iterations.jsonl').read_text().splitlines()]
    require([r['update'] for r in iterations] == list(range(1, 21273)), 'Training update coverage invalid')
    require(all(r['epoch'] == (r['update'] - 1) // 2659 + 1 for r in iterations), 'Training epoch boundaries invalid')
    require(all(np.isfinite(list(r['losses'].values()) + [r['total_gradient_norm']]).all() for r in iterations), 'Nonfinite training log')
    train_times = [sum(r['step_seconds_max_rank'] for r in iterations if r['epoch'] == epoch) for epoch in range(1,9)]
    train_losses = [{k: float(np.mean([r['losses'][k] for r in iterations if r['epoch'] == epoch]))
                    for k in ('sub', 'rank', 'im', 'total')} for epoch in range(1, 9)]
    native = table['metrics'][np.arange(12146), table['selected']].astype(float)
    delta = expected[:,6] - native[:,6]
    speed = np.linalg.norm(saved['ego_status'][:, :2], axis=-1)
    yaw = np.abs(table['poses64'][np.arange(12146), table['selected'], -1, 2])
    masks = dict(stationary=speed < .5, slow=(speed >= .5) & (speed < 5),
                 medium=(speed >= 5) & (speed < 10), fast=speed >= 10,
                 straight=yaw < .2, turning=yaw >= .2)
    slices = {name: dict(samples=int(mask.sum()), delta_PDMS=float(delta[mask].mean()),
        native_means=dict(zip(METRICS, native[mask].mean(0).tolist())),
        scorer_means=dict(zip(METRICS, expected[mask].mean(0).tolist())),
        better=int((delta[mask] > 1e-6).sum()), worse=int((delta[mask] < -1e-6).sum()),
        tied=int((np.abs(delta[mask]) <= 1e-6).sum())) for name, mask in masks.items() if mask.any()}
    def penalties(values):
        nc, dac, ep, ttc, comfort = values[:,:5].T
        return np.stack((1-nc, nc*(1-dac), nc*dac*5*(1-ep)/12,
                         nc*dac*5*(1-ttc)/12, nc*dac*2*(1-comfort)/12), -1)
    contributions = (penalties(native) - penalties(expected)).mean(0)
    require(abs(contributions.sum() - delta.mean()) < 1e-6, 'PDMS additive accounting mismatch')
    evidence = [train / 'best_ema.pth', train / 'completed.json', train / 'iterations.jsonl',
                train / 'pipeline_status.json', train / 'best.json', root / 'stage2_gate/release.json',
                test / 'frozen_before_test.json', test / 'choices.npz', test / 'results.json',
                test / 'official/verified.json', test / 'official/navtest.csv', test / 'official/selected_trajectories.npz']
    evidence += [train / f'val_epoch_{epoch}.{suffix}' for epoch in range(1,9) for suffix in ('json','npz')]
    evidence += [test / f'{prefix}{rank}.json' for rank in range(4) for prefix in ('rank_', 'device_rank')]
    summary = dict(passed=True, updates=21272, epochs=8, val_samples_each_epoch=18179, test_samples=12146,
        test_logs=136, best=best, val_pdms=val_pdms, max_val_lookup_mean_error=max(val_errors),
        test_lookup_mean_error=test_mean_error, official_max_error=official_error,
        independent_float64_S_max_error=score_error, independent_float64_argmax_ties=int((reference_score.argmax(-1) != selected).sum()),
        independent_float64_S_worst_regret=score_regret, canonical_poses_bit_exact=True,
        train_val_test_token_log_overlap=0, all_rank_frozen_bit_exact=True, device_nodes_only_4_to_7=True,
        train_step_time_sum_each_epoch=train_times,
        train_loss_means_each_epoch=train_losses,
        val_wall_seconds_each_epoch=[v['full_val_wall_seconds'] for v in val_results],
        train_and_val_wall_seconds=max(r['seconds'] for r in completed['ranks']),
        max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in completed['ranks']),
        selection_outcomes=dict(changed=int((selected != table['selected']).sum()), better=int((delta>1e-6).sum()),
            worse=int((delta < -1e-6).sum()), tied=int((np.abs(delta)<=1e-6).sum())),
        slices=slices, fixed_order_PDMS_delta_accounting=dict(zip(METRICS[:5], contributions.tolist())),
        evidence_sha256={str(p): digest(p) for p in evidence}, audit_source_sha256=digest(__file__))
    atomic_json(args.out, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
