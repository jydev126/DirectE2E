"""Prefix-aware evaluation on all 5,869 non-empty nuScenes val frames (5,119 complete + 750 truncated tails)."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmcv.parallel import DataContainer

from env.e2e.eval_unified_scoring import score_variants
from env.runtime import load_config
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.metric_stp3 import PlanningMetric
from mmdet3d.models.fbbev.planner_head.mmp_geometry import lane_direction_compliance, prefix_valid, safety_geometry


def _eval_bucket(mask, poses, gt, valid, nc, dac, dac_valid, ddc, ddc_valid, nat_cr_prefix, nat_ccr_prefix, ego_speed):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {}
    p = poses[idx, :, :2].astype(np.float64)
    g = gt[idx, :, :2].astype(np.float64)
    v = valid[idx].astype(bool)
    n_steps = v.sum(axis=1)

    err = np.linalg.norm(p - g, axis=-1)  # [M, 6]
    # Per-frame mean L2 over its valid prefix steps
    prefix_ade = (err * v).sum(axis=1) / np.maximum(n_steps, 1)

    # Horizon L2 evaluated strictly on frames having at least 2/4/6 valid steps
    m1 = n_steps >= 2
    m2 = n_steps >= 4
    m3 = n_steps >= 6
    l2_1s = float(err[m1, :2].mean()) if m1.any() else None
    l2_2s = float(err[m2, :4].mean()) if m2.any() else None
    l2_3s = float(err[m3, :6].mean()) if m3.any() else None
    # Per-frame BEV-Planner-style multi-horizon L2 over available horizons (1s/2s/3s) or prefix if <2 steps
    frame_h_l2 = []
    for k in range(len(idx)):
        ns = int(n_steps[k])
        hs = []
        if ns >= 2:
            hs.append(float(err[k, :2].mean()))
        if ns >= 4:
            hs.append(float(err[k, :4].mean()))
        if ns >= 6:
            hs.append(float(err[k, :6].mean()))
        if not hs:
            hs.append(float(err[k, :ns].mean()))
        frame_h_l2.append(float(np.mean(hs)))

    dp_p = np.diff(p, axis=1, prepend=np.zeros((len(idx), 1, 2)))
    dp_g = np.diff(g, axis=1, prepend=np.zeros((len(idx), 1, 2)))
    p_dist_valid = (np.linalg.norm(dp_p, axis=-1) * v).sum(axis=1)
    g_dist_valid = (np.linalg.norm(dp_g, axis=-1) * v).sum(axis=1)
    p_dist_full = np.linalg.norm(dp_p, axis=-1).sum(axis=1)

    dv = dac_valid[idx].astype(bool)
    ddv = ddc_valid[idx].astype(bool)

    return dict(
        samples=int(len(idx)),
        mean_valid_steps=float(n_steps.mean()),
        mean_ego_speed_mps=float(ego_speed[idx].mean()),
        prefix_ade_m=float(prefix_ade.mean()),
        horizon_avg_l2_m=float(np.mean(frame_h_l2)),
        l2_1s_m=l2_1s,
        l2_2s_m=l2_2s,
        l2_3s_m=l2_3s,
        l2_1s_n=int(m1.sum()),
        l2_2s_n=int(m2.sum()),
        l2_3s_n=int(m3.sum()),
        prefix_progress_ratio=float(p_dist_valid.sum() / max(g_dist_valid.sum(), 1e-6)),
        mean_pred_full3s_len_m=float(p_dist_full.mean()),
        mean_pred_prefix_len_m=float(p_dist_valid.mean()),
        mean_gt_prefix_len_m=float(g_dist_valid.mean()),
        geo_prefix_coll_rate=float((~nc[idx].astype(bool)).mean()),
        geo_prefix_dac_rate=float(dac[idx][dv].mean()) if dv.any() else None,
        geo_prefix_ddc_rate=float(ddc[idx][ddv].mean()) if ddv.any() else None,
        native_prefix_cr_pct=float(nat_cr_prefix[idx].mean()),
        native_prefix_ccr_pct=float(nat_ccr_prefix[idx].mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, default=Path('eval_results/e2e/nuscenes_base_v2_final_ema'))
    p.add_argument('--cache', type=Path, default=Path('work_dirs/e2e/nuscenes_cache'))
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--out', type=Path, default=Path('eval_results/e2e/nuscenes_prefix_tail_audit.json'))
    a = p.parse_args()
    torch.set_num_threads(4)

    files = [np.load(a.predictions / f'rank{i}.npz', allow_pickle=False) for i in range(4)]
    d = {k: np.concatenate([f[k] for f in files]) for k in files[0].files}
    order = np.argsort(d['index'])
    d = {k: v[order] for k, v in d.items()}
    N = len(d['index'])
    assert N == 6019

    valid = prefix_valid(torch.from_numpy(d['valid'].astype(bool))).numpy()
    n_steps = valid.sum(axis=1)
    complete = n_steps == 6
    truncated = (n_steps >= 1) & (n_steps < 6)
    nonempty = n_steps >= 1
    empty = n_steps == 0

    infos = IndexedSerializedInfos(str(a.data_root / 'bev-next-nuscenes_infos_val.pkl'))
    ego_speed = np.array([np.hypot(infos[i]['gt_ego_lcf_feat'][0], infos[i]['gt_ego_lcf_feat'][1]) for i in range(N)])

    # Load existing native CR/CCR for the 5,119 complete frames, and compute exact native prefix CR/CCR for the 750 truncated frames!
    nat_cr_prefix = np.zeros(N, dtype=np.float64)
    nat_ccr_prefix = np.zeros(N, dtype=np.float64)
    nat_cr_havg = np.zeros(N, dtype=np.float64)
    nat_ccr_havg = np.zeros(N, dtype=np.float64)

    for r in range(4):
        for line in (a.predictions / f'native_rank{r}.jsonl').open():
            rec = json.loads(line)
            i = rec['index']
            nat_cr_prefix[i] = float(rec['CR_3'])   # any collision over full 6-step prefix
            nat_ccr_prefix[i] = float(rec['CCR_3'])
            nat_cr_havg[i] = float((rec['CR_1'] + rec['CR_2'] + rec['CR_3']) / 3.0)
            nat_ccr_havg[i] = float((rec['CCR_1'] + rec['CCR_2'] + rec['CCR_3']) / 3.0)

    # Build native dataset ONLY for the 750 truncated frames (fast, ~30s)
    cfg = load_config(Path('configs/bev_next/bev_planner.py'))
    steps_map = {s.type: s for s in cfg.data.test.pipeline[0].transforms}
    cfg.data.test.pipeline = [steps_map['LoadVectorMap'], steps_map['LoadFutBoxInfo']]
    ds = build_dataset(dict(cfg.data.test, test_mode=True))
    metric = PlanningMetric()

    trunc_idx = np.flatnonzero(truncated)
    for cnt, i in enumerate(trunc_idx, 1):
        ns = int(n_steps[i])
        sample = ds.get_data_info(int(i))
        sample.update(ori_ego_pose=sample['ego_pose'].clone(), rotate_bda=0.0, flip_dx=False, flip_dy=False)
        sample = ds.pipeline.transforms[0](sample)
        if not sample['has_valid_map']:
            sample['map_gt_labels_3d'] = DataContainer(torch.empty(0, dtype=torch.long))
            sample['map_gt_bboxes_3d'] = DataContainer(SimpleNamespace(fixed_num_sampled_points=torch.empty(0, 20, 2)), cpu_only=True)
        sample = ds.pipeline.transforms[1](sample)

        def _mask(key):
            val = sample[key]
            while not isinstance(val, torch.Tensor):
                val = val.data if hasattr(val, 'data') else val[0]
            return val[None] if val.ndim == 3 else val

        pred = torch.tensor(d['poses'][i, :ns, :2], dtype=torch.float32)[None]
        gt_t = torch.tensor(d['target'][i, :ns, :2], dtype=torch.float32)[None]
        seg_cr = _mask('gt_fut_segmentations')[:, :ns]
        seg_ccr = _mask('gt_fut_segmentations_plus')[:, :ns]
        _, c_cr = metric.evaluate_coll(pred, gt_t, seg_cr, index=[int(i)], ignore_gt=False)
        _, c_ccr = metric.evaluate_coll(pred, gt_t, seg_ccr, index=[int(i)], ignore_gt=False)
        nat_cr_prefix[i] = 100.0 * float(c_cr.max())
        nat_ccr_prefix[i] = 100.0 * float(c_ccr.max())
        # Available-horizon average (same convention as 1s/2s/3s avg)
        cr_hs, ccr_hs = [], []
        for h in (2, 4, 6):
            if ns >= h:
                cr_hs.append(100.0 * float(c_cr.reshape(-1)[:h].max()))
                ccr_hs.append(100.0 * float(c_ccr.reshape(-1)[:h].max()))
        if not cr_hs:
            cr_hs.append(nat_cr_prefix[i])
            ccr_hs.append(nat_ccr_prefix[i])
        nat_cr_havg[i] = float(np.mean(cr_hs))
        nat_ccr_havg[i] = float(np.mean(ccr_hs))
        if cnt % 250 == 0 or cnt == len(trunc_idx):
            print(f'[native_trunc] {cnt}/{len(trunc_idx)}', flush=True)

    # Geometry prefix evaluation already stored in rank NPZ for saved expected_pdms; verify & also compute for pure_im_top1 and unified_zero_fit!
    vc = a.cache / 'val'
    fboxes = np.load(vc / 'future_boxes.npy', mmap_mode='r')
    fvalid = np.load(vc / 'future_valid.npy', mmap_mode='r')
    sdf = np.load(vc / 'sdf.npy', mmap_mode='r')
    lane_dir = np.load(vc / 'lane_dir.npy', mmap_mode='r')
    has_map = np.load(vc / 'has_valid_map.npy', mmap_mode='r')

    sel_map = score_variants(d['z_safe'], d['z_im'], d['layer2_traj'].astype(np.float64))
    out = dict(
        counts=dict(total=N, complete_6step=int(complete.sum()), truncated_1to5step=int(truncated.sum()), empty_0step=int(empty.sum()), nonempty=int(nonempty.sum())),
        saved_expected_pdms={},
        by_valid_steps={},
        variants_nonempty_prefix={},
    )

    # 1. Detailed breakdown for saved expected_pdms
    for bname, bmask in [('complete_5119', complete), ('truncated_750', truncated), ('all_nonempty_5869', nonempty)]:
        rec = _eval_bucket(
            bmask, d['poses'], d['target'], valid,
            d['nc'], d['dac'], d['dac_valid'], d['ddc'], d['ddc_valid'],
            nat_cr_prefix, nat_ccr_prefix, ego_speed,
        )
        rec['native_horizon_avg_cr_pct'] = float(nat_cr_havg[bmask].mean())
        rec['native_horizon_avg_ccr_pct'] = float(nat_ccr_havg[bmask].mean())
        out['saved_expected_pdms'][bname] = rec

    # 2. Step-by-step (1..6 valid steps) breakdown for saved expected_pdms
    for s_len in range(1, 7):
        bm = n_steps == s_len
        rec = _eval_bucket(
            bm, d['poses'], d['target'], valid,
            d['nc'], d['dac'], d['dac_valid'], d['ddc'], d['ddc_valid'],
            nat_cr_prefix, nat_ccr_prefix, ego_speed,
        )
        rec['native_horizon_avg_cr_pct'] = float(nat_cr_havg[bm].mean())
        rec['native_horizon_avg_ccr_pct'] = float(nat_ccr_havg[bm].mean())
        out['by_valid_steps'][f'{s_len}_steps_{s_len*0.5:.1f}s'] = rec

    # 3. Also check empty 0-step frames (150 frames): does the model keep driving normally (not collapse to 0)?
    ep_p = d['poses'][empty, :, :2].astype(np.float64)
    ep_len = np.linalg.norm(np.diff(ep_p, axis=1, prepend=np.zeros((int(empty.sum()), 1, 2))), axis=-1).sum(-1)
    out['empty_150_sanity'] = dict(
        samples=int(empty.sum()),
        mean_ego_speed_mps=float(ego_speed[empty].mean()),
        mean_pred_3s_len_m=float(ep_len.mean()),
        expected_const_vel_3s_len_m=float((ego_speed[empty] * 3.0).mean()),
    )

    # 4. Prefix geometry comparison across expected_pdms / pure_im_top1 / unified_zero_fit on all 5,869 nonempty frames
    for vname in ('expected_pdms', 'pure_im_top1', 'unified_zero_fit'):
        idx_v = sel_map[vname]
        rows_all = np.arange(N)
        v_xy = d['layer2_traj'][rows_all, idx_v]
        v_hv = d['layer2_heading'][rows_all, idx_v]
        v_yaw = np.arctan2(v_hv[..., 0], v_hv[..., 1])
        v_poses = np.concatenate([v_xy, v_yaw[..., None]], axis=-1)
        # Recompute geometry on nonempty frames
        nc_v = np.ones(N, dtype=bool)
        dac_v = np.ones(N, dtype=bool); dac_m = np.zeros(N, dtype=bool)
        ddc_v = np.ones(N, dtype=bool); ddc_m = np.zeros(N, dtype=bool)
        ne_idx = np.flatnonzero(nonempty)
        for s in range(0, len(ne_idx), 128):
            ids = ne_idx[s:s+128]
            geo = safety_geometry(
                torch.from_numpy(v_xy[ids][:, None]),
                torch.from_numpy(valid[ids]),
                torch.from_numpy(np.array(fboxes[ids])),
                torch.from_numpy(np.array(fvalid[ids])),
                torch.from_numpy(np.array(sdf[ids])),
                torch.from_numpy(np.array(has_map[ids])),
                exempt_stopped=False,
                path_heading=torch.from_numpy(v_yaw[ids][:, None]),
            )
            ddc_o = lane_direction_compliance(
                torch.from_numpy(v_xy[ids][:, None]),
                torch.from_numpy(valid[ids]),
                torch.from_numpy(np.array(lane_dir[ids])),
                torch.from_numpy(np.array(has_map[ids])),
            )
            nc_v[ids] = geo['nc'][:, 0].numpy()
            dac_v[ids] = geo['dac'][:, 0].numpy(); dac_m[ids] = geo['dac_valid'][:, 0].numpy()
            ddc_v[ids] = ddc_o['ddc'][:, 0].numpy(); ddc_m[ids] = ddc_o['ddc_valid'][:, 0].numpy()
        out['variants_nonempty_prefix'][vname] = dict(
            complete_5119=_eval_bucket(complete, v_poses, d['target'], valid, nc_v, dac_v, dac_m, ddc_v, ddc_m, np.zeros(N), np.zeros(N), ego_speed),
            truncated_750=_eval_bucket(truncated, v_poses, d['target'], valid, nc_v, dac_v, dac_m, ddc_v, ddc_m, np.zeros(N), np.zeros(N), ego_speed),
            all_nonempty_5869=_eval_bucket(nonempty, v_poses, d['target'], valid, nc_v, dac_v, dac_m, ddc_v, ddc_m, np.zeros(N), np.zeros(N), ego_speed),
        )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
