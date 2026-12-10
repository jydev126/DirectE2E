"""Evaluate one unified zero-fitting scoring family on both nuScenes and NAVSIM."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.nuscenes_e2e_losses import quality_targets


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def _neighborhood_smooth(q_mat, traj, sigma, alpha):
    """Gaussian spatial-neighborhood consensus on safety probabilities [N, K, D]."""
    # traj: [N, K, T, 2]
    N, K = traj.shape[:2]
    out = np.empty_like(q_mat)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for s in range(0, N, 512):
        e = min(N, s + 512)
        t = traj[s:e]  # [B, K, T, 2]
        diff = t[:, :, None, :, :] - t[:, None, :, :, :]  # [B, K, K, T, 2]
        ade = np.linalg.norm(diff, axis=-1).mean(axis=-1)  # [B, K, K]
        w = np.exp(-(ade * ade) * inv_2s2)
        w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-8)
        nb_q = np.einsum('bij,bjd->bid', w, q_mat[s:e])
        out[s:e] = (1.0 - alpha) * q_mat[s:e] + alpha * nb_q
    return out


def score_variants(z_safe, z_im, traj):
    """Return dict[name -> selected_idx (N,)] using identical zero-fitting rules."""
    q_raw = _sigmoid(z_safe).astype(np.float64)
    q_unb = q_raw.copy()
    for d in (0, 1, 2, 4, 5):
        if d < q_unb.shape[-1]:
            q_unb[..., d] = np.clip((q_raw[..., d] - 0.02) / 0.96, 1e-6, 1.0)
    log_im = _log_softmax(z_im.astype(np.float64))
    max_im = log_im.max(axis=-1, keepdims=True)
    rel_im = log_im - max_im
    abs_corr = np.minimum(log_im + 4.0, 0.0)
    has_ddc = q_raw.shape[-1] >= 6

    def pdms_log(q, w_ddc=1.0, ep_override=None):
        ep = q[..., 3] if ep_override is None else ep_override
        s = (
            np.log(q[..., 0] + 1e-6)
            + np.log(q[..., 1] + 1e-6)
            + np.log((5.0 * ep + 5.0 * q[..., 2] + 2.0 * q[..., 4]) / 12.0 + 1e-6)
        )
        if has_ddc and w_ddc > 0:
            s = s + w_ddc * np.log(q[..., 5] + 1e-6)
        return s

    # Precompute neighborhood smoothed q_unb (safety dims 0,1,2,5)
    q_nb_05 = q_raw.copy()
    q_nb_05[..., [0, 1, 2]] = _neighborhood_smooth(q_raw[..., [0, 1, 2]], traj, 0.5, 0.5)
    if has_ddc:
        q_nb_05[..., 5:6] = _neighborhood_smooth(q_raw[..., 5:6], traj, 0.5, 0.5)

    q_nb_075 = q_raw.copy()
    q_nb_075[..., [0, 1, 2]] = _neighborhood_smooth(q_raw[..., [0, 1, 2]], traj, 0.75, 0.25)
    if has_ddc:
        q_nb_075[..., 5:6] = _neighborhood_smooth(q_raw[..., 5:6], traj, 0.75, 0.25)

    q_unb_nb = q_unb.copy()
    q_unb_nb[..., [0, 1, 2]] = _neighborhood_smooth(q_unb[..., [0, 1, 2]], traj, 0.75, 0.25)
    if has_ddc:
        q_unb_nb[..., 5:6] = _neighborhood_smooth(q_unb[..., 5:6], traj, 0.75, 0.25)

    # Stopped-creep guard: when imitation top-1 trajectory length < 1.0 m, neutralize EP advantage
    # by replacing EP with constant 1.0 (matches official <5m/stopped progress neutrality).
    dp = np.diff(traj, axis=2, prepend=np.zeros_like(traj[:, :, :1]))
    plen = np.linalg.norm(dp, axis=-1).sum(axis=-1)  # [N, K]
    im1 = z_im.argmax(axis=-1)
    im1_len = plen[np.arange(len(im1)), im1]  # [N]
    ep_stop_guarded = np.where((im1_len < 1.0)[:, None], np.ones_like(q_unb_nb[..., 3]), q_unb_nb[..., 3])

    variants = {
        'expected_pdms': pdms_log(q_raw, 1.0) + 0.01 * log_im + 0.2 * abs_corr,
        'pure_im_top1': z_im.astype(np.float64),
        'unbiased_ls': pdms_log(q_unb, 1.0) + 0.01 * log_im + 0.2 * abs_corr,
        'w_ddc_0.25': pdms_log(q_raw, 0.25) + 0.01 * log_im + 0.2 * abs_corr,
        'rel_corridor_2.5_s0.5': pdms_log(q_raw, 1.0) + 0.01 * log_im + 0.5 * np.minimum(rel_im + 2.5, 0.0),
        'rel_corridor_2.0_s1.0': pdms_log(q_raw, 1.0) + 0.01 * log_im + 1.0 * np.minimum(rel_im + 2.0, 0.0),
        'nb_s0.5_a0.5': pdms_log(q_nb_05, 1.0) + 0.01 * log_im + 0.2 * abs_corr,
        'nb_s0.75_a0.25': pdms_log(q_nb_075, 1.0) + 0.01 * log_im + 0.2 * abs_corr,
        'unified_zero_fit': (
            pdms_log(q_unb_nb, 0.25, ep_override=ep_stop_guarded)
            + 0.02 * log_im
            + 0.5 * np.minimum(rel_im + 2.5, 0.0)
        ),
    }
    return {k: v.argmax(axis=-1) for k, v in variants.items()}


def eval_nuscenes(eval_dir: Path, cache_dir: Path, data_root: Path):
    files = [np.load(eval_dir / f'rank{i}.npz', allow_pickle=False) for i in range(4)]
    d = {k: np.concatenate([f[k] for f in files]) for k in files[0].files}
    order = np.argsort(d['index'])
    d = {k: v[order] for k, v in d.items()}
    valid = d['valid'].astype(bool)
    comp = np.flatnonzero(valid.all(axis=1))
    N = len(comp)
    rows = np.arange(N)

    traj = d['layer2_traj'][comp].astype(np.float64)
    gt = d['target'][comp, :, :2].astype(np.float64)
    z_safe = d['z_safe'][comp]
    z_im = d['z_im'][comp]
    sel_map = score_variants(z_safe, z_im, traj)

    # Precompute per-proposal L2 & length
    l2_all = np.linalg.norm(traj - gt[:, None], axis=-1)  # [N, 64, 6]
    avg_l2_all = (l2_all[..., :2].mean(-1) + l2_all[..., :4].mean(-1) + l2_all[..., :6].mean(-1)) / 3.0
    dp = np.diff(traj, axis=2, prepend=np.zeros_like(traj[:, :, :1]))
    plen = np.linalg.norm(dp, axis=-1).sum(-1)
    gtdp = np.diff(gt, axis=1, prepend=np.zeros_like(gt[:, :1]))
    gt_len = np.linalg.norm(gtdp, axis=-1).sum(-1)
    stopped = gt_len < 0.5

    # Compute geometry safety for each variant's selected trajectory on all 5119 complete frames
    infos = IndexedSerializedInfos(str(data_root / 'bev-next-nuscenes_infos_val.pkl'))
    vc = cache_dir / 'val'
    fboxes = np.load(vc / 'future_boxes.npy', mmap_mode='r')
    fvalid = np.load(vc / 'future_valid.npy', mmap_mode='r')
    sdf = np.load(vc / 'sdf.npy', mmap_mode='r')
    lane_dir = np.load(vc / 'lane_dir.npy', mmap_mode='r')
    has_map = np.load(vc / 'has_valid_map.npy', mmap_mode='r')

    ego_all = np.stack([np.nan_to_num(infos[int(i)]['gt_ego_lcf_feat'][:4]) for i in comp]).astype(np.float32)
    hvec_all = d['layer2_heading'][comp]

    results = {}
    for name, idx in sel_map.items():
        # Evaluate geometry on selected trajectory [N, 1, 6, 2]
        nc_list, dac_list, dac_m_list, ttc_list, ddc_list, ddc_m_list = [], [], [], [], [], []
        for s in range(0, N, 128):
            e = min(N, s + 128)
            sl = slice(s, e)
            ids = comp[sl]
            sel_i = idx[sl]
            r_loc = np.arange(e - s)
            sel_traj = torch.from_numpy(traj[sl][r_loc, sel_i][:, None].astype(np.float32))
            hv = torch.from_numpy(hvec_all[sl][r_loc, sel_i][:, None].astype(np.float32))
            ph = torch.atan2(hv[..., 0], hv[..., 1])
            labels = dict(
                future_boxes=torch.from_numpy(np.array(fboxes[ids])),
                future_valid=torch.from_numpy(np.array(fvalid[ids])),
                sdf=torch.from_numpy(np.array(sdf[ids])),
                lane_dir=torch.from_numpy(np.array(lane_dir[ids])),
                has_valid_map=torch.from_numpy(np.array(has_map[ids])),
            )
            t, m = quality_targets(
                sel_traj,
                torch.from_numpy(gt[sl].astype(np.float32)),
                torch.ones(e - s, 6, dtype=torch.bool),
                labels,
                torch.from_numpy(ego_all[sl]),
                path_heading=ph,
                include_ddc=True,
            )
            tn, mn = t[:, 0].numpy(), m[:, 0].numpy() > 0.5
            nc_list.append(tn[:, 0])
            dac_list.append(tn[:, 1]); dac_m_list.append(mn[:, 1])
            ttc_list.append(tn[:, 2])
            ddc_list.append(tn[:, 5]); ddc_m_list.append(mn[:, 5])
        nc = np.concatenate(nc_list)
        dac = np.concatenate(dac_list); dac_m = np.concatenate(dac_m_list)
        ttc = np.concatenate(ttc_list)
        ddc = np.concatenate(ddc_list); ddc_m = np.concatenate(ddc_m_list)
        results[name] = dict(
            avg_l2=float(avg_l2_all[rows, idx].mean()),
            l2_1s=float(l2_all[rows, idx, :2].mean()),
            l2_2s=float(l2_all[rows, idx, :4].mean()),
            l2_3s=float(l2_all[rows, idx, :6].mean()),
            progress_ratio=float(plen[rows, idx].sum() / gt_len.sum()),
            stopped_mean_len_m=float(plen[rows[stopped], idx[stopped]].mean()),
            stopped_avg_l2=float(avg_l2_all[rows[stopped], idx[stopped]].mean()),
            stopped_creep_gt1m_rate=float((plen[rows[stopped], idx[stopped]] > 1.0).mean()),
            geo_coll_rate=float((1.0 - nc).mean()),
            dac_rate=float(dac[dac_m].mean()),
            ttc_rate=float(ttc.mean()),
            ddc_rate=float(ddc[ddc_m].mean()),
        )
    return results, sel_map


def eval_navsim(table_path: Path):
    tbl = np.load(table_path)
    m = tbl['metrics']  # [N, 64, 7]: NC, DAC, EP, TTC, Comfort, DDC, score
    z_safe = tbl['z_safe']
    z_im = tbl['z_im']
    traj = tbl['poses64'][..., :2]
    N = len(z_im)
    rows = np.arange(N)
    sel_map = score_variants(z_safe, z_im, traj)
    dp = np.diff(traj, axis=2, prepend=np.zeros_like(traj[:, :, :1]))
    plen = np.linalg.norm(dp, axis=-1).sum(-1)
    results = {}
    for name, idx in sel_map.items():
        ms = m[rows, idx]
        results[name] = dict(
            pdms=float(ms[:, 6].mean()),
            nc=float(ms[:, 0].mean()),
            dac=float(ms[:, 1].mean()),
            ep=float(ms[:, 2].mean()),
            ttc=float(ms[:, 3].mean()),
            comfort=float(ms[:, 4].mean()),
            ddc=float(ms[:, 5].mean()),
            mean_length_m=float(plen[rows, idx].mean()),
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nuscenes-eval', type=Path, default=Path('eval_results/e2e/nuscenes_base_v2_final_ema'))
    p.add_argument('--nuscenes-cache', type=Path, default=Path('work_dirs/e2e/nuscenes_cache'))
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--navsim-table', type=Path, default=Path('eval_results/e2e/navsim_base_final_ema_pdms_raw/all64_pdm_table.npz'))
    p.add_argument('--out', type=Path, default=Path('eval_results/e2e/unified_scoring_audit.json'))
    a = p.parse_args()
    torch.set_num_threads(4)
    nusc_res, _ = eval_nuscenes(a.nuscenes_eval, a.nuscenes_cache, a.data_root)
    nav_res = eval_navsim(a.navsim_table)
    out = dict(
        note='Diagnostic-only unified zero-fitting scoring audit across nuScenes (5119 complete val) and NAVSIM (12146 navtest).',
        nuscenes=nusc_res,
        navsim=nav_res,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + '\n')
    print('=== nuScenes (5119 complete val) ===')
    for k, v in nusc_res.items():
        print(
            f"  {k:22s}: avgL2={v['avg_l2']:.4f} stopL={v['stopped_mean_len_m']:.2f}m "
            f"stop>1m={v['stopped_creep_gt1m_rate']*100:4.1f}% prog={v['progress_ratio']:.4f} "
            f"geoCR={v['geo_coll_rate']*100:.2f}% DAC={v['dac_rate']*100:.2f}% TTC={v['ttc_rate']*100:.2f}% DDC={v['ddc_rate']*100:.2f}%"
        )
    print('=== NAVSIM (12146 navtest) ===')
    for k, v in nav_res.items():
        print(
            f"  {k:22s}: PDMS={v['pdms']:.5f} NC={v['nc']:.4f} DAC={v['dac']:.4f} "
            f"EP={v['ep']:.4f} TTC={v['ttc']:.4f} Comf={v['comfort']:.4f} DDC={v['ddc']:.4f} len={v['mean_length_m']:.2f}m"
        )


if __name__ == '__main__':
    main()
