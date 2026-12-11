"""Re-audit existing smoke tensors under the user's explicit near-tie/tail rule."""
import argparse
from pathlib import Path

import numpy as np

from env.e2e.audit_navsim_listwise import collect
from env.e2e.listwise_cache import atomic_json, digest, read


def review(a):
    data, z, inventory = collect(a)
    prior = read(a.prior_gate)
    attribution = read(a.attribution)
    if data['split'] != 'smoke' or len(z['tokens']) != 64:
        raise ValueError('Requires the unchanged fixed 64-token smoke')
    if prior['identity_sha256'] != data['identity_sha256'] or prior['inventory'] != inventory:
        raise ValueError('Prior numerical evidence belongs to different inputs')
    if attribution['manifest_sha256'] != digest(a.manifest):
        raise ValueError('Eight-token attribution identity mismatch')
    if digest(a.attribution_source) != attribution['source_sha256']:
        raise ValueError('Attribution source changed')
    if attribution['tokens'] != z['tokens'][:8].tolist():
        raise ValueError('Attribution did not use the fixed eight tokens')
    ref = np.load(data['identity']['reference'], allow_pickle=False)
    lookup = {t: i for i, t in enumerate(ref['tokens'])}
    ids = np.array([lookup[t] for t in z['tokens']]); rows = np.arange(64)
    old_poses = ref['poses64'][ids]
    xy = np.abs(z['poses64'][..., :2] - old_poses[..., :2])
    delta = z['poses64'][..., 2] - old_poses[..., 2]
    signed = np.arctan2(np.sin(delta), np.cos(delta)); yaw = np.abs(signed)
    old_m = ref['metrics'][ids].astype(np.float64); new_m = z['metrics'].astype(np.float64)
    old_idx = ref['selected'][ids].astype(int); new_idx = z['selected'].astype(int)
    changes = []
    for i in np.flatnonzero(old_idx != new_idx):
        oi, ni = old_idx[i], new_idx[i]
        changes.append(dict(token=str(z['tokens'][i]), old_index=int(oi), new_index=int(ni),
            old_score_margin=float(ref['score'][ids[i], oi]-ref['score'][ids[i], ni]),
            new_score_margin=float(z['native_score'][i, ni]-z['native_score'][i, oi]),
            old_pdms=float(old_m[i, oi, 6]), new_pdms=float(new_m[i, ni, 6])))
    ii, kk, tt = np.unravel_index(yaw.argmax(), yaw.shape)
    step = z['poses64'][ii, kk, tt, :2]-(z['poses64'][ii, kk, tt-1, :2] if tt else 0)
    tail = yaw >= .005
    result = dict(protocol='User-authorized Stage 1 near-tie and isolated-yaw-tail release rule',
        identity_sha256=data['identity_sha256'], manifest_sha256=digest(a.manifest),
        samples=64, poses=int(yaw.size), inventory=inventory,
        source_sha256=digest(__file__), prior_gate_sha256=digest(a.prior_gate),
        attribution_sha256=digest(a.attribution), reference_sha256=digest(data['identity']['reference']),
        max_xy_diff=float(xy.max()), p99_xy_diff=float(np.quantile(xy, .99)),
        mean_wrapped_yaw=float(yaw.mean()), p99_wrapped_yaw=float(np.quantile(yaw, .99)),
        max_wrapped_yaw=float(yaw.max()), signed_yaw_mean=float(signed.mean()), signed_yaw_median=float(np.median(signed)),
        poses_over_002=int((yaw > .002).sum()), poses_at_least_005=int(tail.sum()),
        tokens_at_least_005=int(tail.any((1, 2)).sum()),
        worst_yaw=dict(token=str(z['tokens'][ii]), candidate=int(kk), step_one_based=int(tt)+1,
            ego_speed_mps=float(np.linalg.norm(z['ego_status'][ii, :2])), interval_s=.5,
            horizon_s=(int(tt)+1)*.5, candidate_step_m=float(np.linalg.norm(step))),
        same_candidates_max_subscore_error=prior['same_candidates_max_subscore_error'],
        independent_top1_max_error=prior['independent_top1_max_error'],
        freeze=prior['freeze'], native_changes=changes,
        fixed_old_index_mean_delta=float((new_m[rows, old_idx, 6]-old_m[rows, old_idx, 6]).mean()),
        oracle_mean_delta=float((new_m[..., 6].max(-1)-old_m[..., 6].max(-1)).mean()),
        native_top1_mean_delta=float((new_m[rows, new_idx, 6]-old_m[rows, old_idx, 6]).mean()),
        attribution_limits='Fixed-eight features and forward entry points were checked in both FP32 and TF32; historical batches were size 2 with different rank-strided companions.')
    no_input_difference = (all(attribution['features_bit_exact'].values()) and attribution['gt_bit_exact']
        and all(v['poses_bit_exact'] and v['score_bit_exact'] for v in attribution['modes'].values()))
    # Conservative operational evidence for the user's qualitative tail/bias conditions.
    # At most one pose >= 0.005 rad; signed mean and median must both be < 1e-5 rad.
    result['qualitative_checks'] = dict(isolated_tail_definition='At most one of 32768 poses >= 0.005 rad',
        no_systematic_offset_definition='Absolute signed mean and median both < 1e-5 rad')
    result['checks'] = dict(inputs_and_forward=no_input_difference,
        freeze=prior['freeze']['passed'] and prior['freeze']['xy_bit_exact'] and prior['freeze']['heading_bit_exact'],
        same_candidates=result['same_candidates_max_subscore_error'] < 1e-6,
        independent_top1=result['independent_top1_max_error'] < 1e-6,
        max_xy=result['max_xy_diff'] < .005, p99_xy=result['p99_xy_diff'] < .001,
        fixed_old_index=abs(result['fixed_old_index_mean_delta']) < 1e-4,
        oracle=abs(result['oracle_mean_delta']) < 1e-4,
        changed_only_near_ties=all(0 <= c['old_score_margin'] < 1e-4 and 0 <= c['new_score_margin'] < 1e-4 for c in changes),
        p99_yaw=result['p99_wrapped_yaw'] < .002, max_yaw=result['max_wrapped_yaw'] < .01,
        isolated_yaw_tail=result['poses_at_least_005'] <= 1,
        no_systematic_yaw_offset=abs(result['signed_yaw_mean']) < 1e-5 and abs(result['signed_yaw_median']) < 1e-5)
    result['passed'] = all(result['checks'].values())
    atomic_json(a.out, result)
    print(result, flush=True)
    if not result['passed']:
        raise ValueError('User-authorized release conditions failed; no full work')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'raw', 'scored', 'prior-gate', 'attribution', 'attribution-source', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=True)
    review(p.parse_args())


if __name__ == '__main__':
    main()
