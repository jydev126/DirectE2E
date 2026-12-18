"""Pure-CPU exact all-64-proposal official NAVSIM PDM table builder and zero-fit diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import lzma
import os
from pathlib import Path
import pickle
import time

import numpy as np
import yaml


METRIC_NAMES = (
    'no_at_fault_collisions',
    'drivable_area_compliance',
    'ego_progress',
    'time_to_collision_within_bound',
    'comfort',
    'driving_direction_compliance',
    'score',
)


def _score_token_all64(item, *, return_states=False):
    token, cache_file, poses64 = item
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    with lzma.open(cache_file, 'rb') as stream:
        metric_cache = pickle.load(stream)

    sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    initial_ego_state = metric_cache.ego_state

    pdm_states = get_trajectory_as_array(metric_cache.trajectory, sampling, initial_ego_state.time_point)
    pred_list = [
        get_trajectory_as_array(
            transform_trajectory(Trajectory(poses=poses64[k]), initial_ego_state),
            sampling,
            initial_ego_state.time_point,
        )
        for k in range(poses64.shape[0])
    ]
    all_states = np.concatenate([pdm_states[None, ...], np.stack(pred_list, axis=0)], axis=0)
    simulated = simulator.simulate_proposals(all_states, initial_ego_state)

    out = np.empty((poses64.shape[0], 7), dtype=np.float32)
    pdm_sim = simulated[0:1]
    for k in range(poses64.shape[0]):
        scorer = PDMScorer(sampling, PDMScorerConfig())
        pair = np.concatenate([pdm_sim, simulated[k + 1 : k + 2]], axis=0)
        scores = scorer.score_proposals(
            pair,
            metric_cache.observation,
            metric_cache.centerline,
            metric_cache.route_lane_ids,
            metric_cache.drivable_area_map,
        )
        out[k, 0] = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, 1]
        out[k, 1] = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 1]
        out[k, 2] = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, 1]
        out[k, 3] = scorer._weighted_metrics[WeightedMetricIndex.TTC, 1]
        out[k, 4] = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, 1]
        out[k, 5] = scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, 1]
        out[k, 6] = scores[1]
    if return_states:
        return token, out, simulated[1:]
    return token, out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def _summarize_choice(metrics, chosen, lengths=None):
    rows = np.arange(len(chosen))
    m = metrics[rows, chosen]
    res = {name: float(m[:, i].mean()) for i, name in enumerate(METRIC_NAMES)}
    if lengths is not None:
        res['mean_length_m'] = float(lengths[rows, chosen].mean())
    return res


def _spatial_smooth_q(q, traj, sigma):
    # traj: [N, 64, 8, 2], q: [N, 64, D]
    n = traj.shape[0]
    out = np.empty_like(q)
    inv_2s2 = 0.5 / (sigma * sigma)
    for i in range(n):
        t = traj[i]  # [64, 8, 2]
        diff = t[:, None, :, :] - t[None, :, :, :]
        ade = np.linalg.norm(diff, axis=-1).mean(axis=-1)  # [64, 64]
        w = np.exp(-inv_2s2 * (ade * ade))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
        out[i] = w @ q[i]
    return out


def _run_diagnostics(metrics, z_safe, z_im, disp, traj, selected):
    n = metrics.shape[0]
    rows = np.arange(n)
    q_raw = _sigmoid(z_safe)
    log_im = _log_softmax(z_im)
    p_im = np.exp(log_im)
    rel_log_im = log_im - log_im.max(axis=1, keepdims=True)
    lengths = np.linalg.norm(disp, axis=-1).sum(axis=-1)
    im_ref_len = (p_im * lengths).sum(axis=1, keepdims=True)
    has_ddc = z_safe.shape[-1] >= 6

    # Analytical unbiasing of 0.02 label smoothing (y' = 0.96*y + 0.02) on binary dims (all except EP=3)
    q_unb = q_raw.copy()
    for d in range(q_unb.shape[-1]):
        if d != 3:
            q_unb[..., d] = np.clip((q_unb[..., d] - 0.02) / 0.96, 1e-4, 1.0)

    def _score_expected(q, w_ddc=1.0, ddc_guard=None, w_im=0.01, corridor_mode='abs4', w_corr=0.2,
                        w_nc=1.0, w_dac=1.0, ttc_w=5.0, ep_w=5.0, comf_w=2.0,
                        len_mode=None, w_len=0.0):
        if corridor_mode == 'abs4':
            corr = np.minimum(log_im + 4.0, 0.0)
        elif corridor_mode.startswith('rel'):
            margin = float(corridor_mode[3:])
            corr = np.minimum(rel_log_im + margin, 0.0)
        else:
            raise ValueError(corridor_mode)
        inner = (ep_w * q[..., 3] + ttc_w * q[..., 2] + comf_w * q[..., 4]) / (ep_w + ttc_w + comf_w)
        sc = (
            w_nc * np.log(q[..., 0] + 1e-6)
            + w_dac * np.log(q[..., 1] + 1e-6)
            + np.log(inner + 1e-6)
            + w_im * log_im
            + w_corr * corr
        )
        if has_ddc:
            log_ddc = np.log(q[..., 5] + 1e-6)
            if ddc_guard is not None:
                sc = sc + w_ddc * np.minimum(log_ddc + ddc_guard, 0.0)
            elif w_ddc != 0.0:
                sc = sc + w_ddc * log_ddc
        if len_mode == 'abs5' and w_len != 0.0:
            sc = sc + w_len * np.log(np.maximum(lengths, 5.0))
        elif len_mode == 'gated_rel' and w_len != 0.0:
            gate = q[..., 0] * q[..., 1] * q[..., 2]
            rel_ratio = np.clip(lengths / np.maximum(im_ref_len, 5.0), 0.7, 1.2)
            # Zero gradient for stopped/low-speed scenes (im_ref_len < 5m and length < 5m)
            active = (lengths > 5.0).astype(np.float32)
            sc = sc + w_len * gate * active * np.log(rel_ratio)
        return sc.argmax(axis=1)

    oracle_idx = metrics[:, :, 6].argmax(axis=1)
    variants = {}
    variants['oracle_64'] = _summarize_choice(metrics, oracle_idx, lengths)
    variants['saved_selected'] = _summarize_choice(metrics, selected, lengths)
    variants['expected_pdms_baseline'] = _summarize_choice(metrics, _score_expected(q_raw), lengths)
    variants['pure_im_top1'] = _summarize_choice(metrics, z_im.argmax(axis=1), lengths)
    variants['unbiased_ls'] = _summarize_choice(metrics, _score_expected(q_unb), lengths)

    # DDC weight & soft guard ablations
    variants['w_ddc_0.0'] = _summarize_choice(metrics, _score_expected(q_raw, w_ddc=0.0), lengths)
    variants['w_ddc_0.25'] = _summarize_choice(metrics, _score_expected(q_raw, w_ddc=0.25), lengths)
    variants['w_ddc_0.5'] = _summarize_choice(metrics, _score_expected(q_raw, w_ddc=0.5), lengths)
    variants['ddc_soft_guard_0.1'] = _summarize_choice(metrics, _score_expected(q_raw, w_ddc=1.0, ddc_guard=0.1), lengths)

    # Relative corridor ablations
    for m in (2.0, 2.5, 3.0):
        variants[f'rel_corridor_{m}'] = _summarize_choice(metrics, _score_expected(q_raw, corridor_mode=f'rel{m}'), lengths)

    # Spatial neighborhood consensus ablations
    nb_cache = {}
    for sigma in (0.5, 0.75, 1.0):
        nb_q = _spatial_smooth_q(q_raw, traj, sigma)
        nb_cache[sigma] = nb_q
        for alpha in (0.25, 0.5):
            q_mix = (1.0 - alpha) * q_raw + alpha * nb_q
            variants[f'nb_s{sigma}_a{alpha}'] = _summarize_choice(metrics, _score_expected(q_mix), lengths)

    # Safety-gated relative progress prior
    for wl in (0.15, 0.25):
        variants[f'gated_rel_len_{wl}'] = _summarize_choice(
            metrics, _score_expected(q_raw, len_mode='gated_rel', w_len=wl), lengths
        )

    # Reference V2-A calibrated_pdms (with w_ddc=1 and w_ddc=0)
    def _calibrated(w_ddc=1.0):
        qn = _sigmoid(z_safe[..., 0] / 1.5)
        qd = _sigmoid(z_safe[..., 1] / 2.5)
        qt = _sigmoid(z_safe[..., 2] / 1.5)
        qe = _sigmoid(z_safe[..., 3] / 1.5)
        qc = _sigmoid(z_safe[..., 4] / 1.5)
        corr = np.minimum(log_im + 4.0, 0.0)
        sc = (
            np.log(qn + 1e-6)
            + 1.5 * np.log(qd + 1e-6)
            + np.log((5.0 * qe + 5.0 * qt + 2.0 * qc) / 12.0 + 1e-6)
            + 0.01 * log_im
            + 0.2 * corr
            + 0.25 * np.log(np.maximum(lengths, 5.0))
        )
        if has_ddc and w_ddc != 0.0:
            sc = sc + w_ddc * np.log(_sigmoid(z_safe[..., 5] / 1.5) + 1e-6)
        return sc.argmax(axis=1)

    variants['ref_v2a_calibrated_wddc1'] = _summarize_choice(metrics, _calibrated(1.0), lengths)
    variants['ref_v2a_calibrated_wddc0'] = _summarize_choice(metrics, _calibrated(0.0), lengths)

    # Zero-fit theoretical combination: unbiased_ls + soft DDC guard + nb(0.75, 0.25) + rel_corridor_2.5
    nb_unb = _spatial_smooth_q(q_unb, traj, 0.75)
    q_combo = 0.75 * q_unb + 0.25 * nb_unb
    variants['zero_fit_combo_no_len'] = _summarize_choice(
        metrics,
        _score_expected(q_combo, w_ddc=1.0, ddc_guard=0.1, corridor_mode='rel2.5'),
        lengths,
    )
    variants['zero_fit_combo_gated_len_0.2'] = _summarize_choice(
        metrics,
        _score_expected(q_combo, w_ddc=1.0, ddc_guard=0.1, corridor_mode='rel2.5', len_mode='gated_rel', w_len=0.2),
        lengths,
    )

    # All-64 per-dimension calibration summary (pred vs actual across N*64 proposals)
    dim_map = [
        (0, 'NC', (metrics[:, :, 0] >= 0.999).astype(np.float32)),
        (1, 'DAC', metrics[:, :, 1]),
        (2, 'TTC', metrics[:, :, 3]),
        (3, 'EP', metrics[:, :, 2]),
        (4, 'Comfort', metrics[:, :, 4]),
    ]
    if has_ddc:
        dim_map.append((5, 'DDC', (metrics[:, :, 5] >= 0.999).astype(np.float32)))
    calibration = {}
    for d, name, gt in dim_map:
        p = q_raw[:, :, d]
        pu = q_unb[:, :, d]
        brier = float(np.mean((p - gt) ** 2))
        brier_u = float(np.mean((pu - gt) ** 2))
        calibration[name] = dict(
            pred_mean=float(p.mean()),
            unbiased_pred_mean=float(pu.mean()),
            actual_mean=float(gt.mean()),
            brier_raw=brier,
            brier_unbiased=brier_u,
        )

    return dict(
        diagnostic_only_not_for_tuning=True,
        samples=int(n),
        variants=variants,
        all64_calibration=calibration,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--limit', type=int, default=0, help='Optional token cap for exactness smoke')
    p.add_argument('--out-npz', type=Path, required=True)
    p.add_argument('--out-json', type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    split_path = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    expected_set = set(yaml.safe_load(split_path.read_text())['tokens'])

    from navsim.common.dataloader import MetricCacheLoader
    cache_paths = MetricCacheLoader(args.cache_dir.resolve()).metric_cache_paths

    csv_map = {}
    with (args.raw_root / 'navtest_merged.csv').open() as f:
        for r in csv.DictReader(f):
            tok = r.get('token', '')
            if len(tok) == 16:
                csv_map[tok] = np.array([float(r[k]) for k in METRIC_NAMES], dtype=np.float32)

    records = []
    seen = set()
    for s in range(args.shards):
        matches = glob.glob(str(args.raw_root / f'shard_{s}' / f'navtest_shard_{s}_of_{args.shards}_*'))
        if len(matches) != 1:
            raise RuntimeError(f'Expected 1 shard dir for shard {s}, found {matches}')
        sdir = Path(matches[0])
        schema = json.loads((sdir / 'raw_head_schema.json').read_text())
        fields = {f['name']: f for f in schema['fields']}
        tokens = json.loads((sdir / 'raw_head_tokens.json').read_text())
        with (sdir / 'raw_head.npyseq').open('rb') as fp:
            for tok in tokens:
                raw = np.load(fp, allow_pickle=False)
                if tok in seen or tok not in expected_set:
                    raise ValueError(f'Invalid/duplicate token: {tok}')
                seen.add(tok)

                def gf(name):
                    sp = fields[name]
                    return raw[sp['start'] : sp['end']].reshape(sp['shape']).astype(np.float32)

                xy = gf('layer_2_traj')
                hdg = gf('layer_2_heading')
                yaw = np.arctan2(hdg[..., 0], hdg[..., 1])[..., None]
                poses64 = np.concatenate([xy, yaw], axis=-1).astype(np.float32)
                records.append((
                    tok,
                    str(cache_paths[tok]),
                    poses64,
                    gf('z_safe'),
                    gf('z_im'),
                    gf('layer_2_disp'),
                    gf('layer_1_traj'),
                    int(gf('selected')[0]),
                ))
                if args.limit > 0 and len(records) >= args.limit:
                    break
        if args.limit > 0 and len(records) >= args.limit:
            break

    if args.limit == 0 and seen != expected_set:
        raise ValueError(f'Token coverage mismatch: {len(seen)} vs {len(expected_set)}')
    records.sort(key=lambda r: r[0])

    n = len(records)
    work = [(r[0], r[1], r[2]) for r in records]
    metrics = np.empty((n, 64, 7), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (tok, m64) in enumerate(pool.map(_score_token_all64, work, chunksize=8)):
            assert tok == records[i][0]
            metrics[i] = m64
            if (i + 1) % 1000 == 0 or (i + 1) == n:
                print(f'[all64] {i + 1}/{n} scored ({time.perf_counter() - t0:.1f}s)', flush=True)

    tokens_arr = np.array([r[0] for r in records])
    poses64_arr = np.stack([r[2] for r in records])
    z_safe_arr = np.stack([r[3] for r in records])
    z_im_arr = np.stack([r[4] for r in records])
    disp_arr = np.stack([r[5] for r in records])
    l1_traj_arr = np.stack([r[6] for r in records])
    selected_arr = np.array([r[7] for r in records], dtype=np.int32)

    # Exactness verification against official navtest_merged.csv
    csv_ref = np.stack([csv_map[t] for t in tokens_arr])
    sel_metrics = metrics[np.arange(n), selected_arr]
    max_err = float(np.abs(sel_metrics - csv_ref).max())
    if max_err >= 1e-5:
        raise RuntimeError(f'Exactness check failed: max_csv_error={max_err:.3e} >= 1e-5')

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_npz,
        tokens=tokens_arr,
        metrics=metrics,
        z_safe=z_safe_arr,
        z_im=z_im_arr,
        selected=selected_arr,
        poses64=poses64_arr,
        layer_2_disp=disp_arr,
        layer_1_traj=l1_traj_arr,
    )

    diag = _run_diagnostics(metrics, z_safe_arr, z_im_arr, disp_arr, poses64_arr[..., :2], selected_arr)
    diag['max_csv_error'] = max_err
    diag['seconds'] = time.perf_counter() - t0
    diag['raw_root'] = str(args.raw_root)
    diag['out_npz'] = str(args.out_npz)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(diag, indent=2) + '\n')
    print(json.dumps(dict(samples=n, max_csv_error=max_err, seconds=diag['seconds'], oracle=diag['variants']['oracle_64']), indent=2))


if __name__ == '__main__':
    main()
