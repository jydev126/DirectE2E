"""Strict zero-leakage navtrain-val calibration, rule selection, and reranker training; single frozen navtest eval."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TEST_METRIC_NAMES = (
    'no_at_fault_collisions',
    'drivable_area_compliance',
    'ego_progress',
    'time_to_collision_within_bound',
    'comfort',
    'driving_direction_compliance',
    'score',
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def _make_log_folds(log_names, k=5):
    uniq = sorted(set(log_names.tolist()))
    # Deterministic round-robin assignment by sorted log name
    log_to_fold = {lg: i % k for i, lg in enumerate(uniq)}
    return np.array([log_to_fold[lg] for lg in log_names], dtype=np.int32)


def _fit_platt(z_safe, gt_quality, gt_mask):
    """Fit 6-dim Platt scaling sigmoid(a_d * z_d + b_d) via L-BFGS on navtrain-val train fold only."""
    d_dim = z_safe.shape[-1]
    a_out = np.ones(d_dim, dtype=np.float32)
    b_out = np.zeros(d_dim, dtype=np.float32)
    for d in range(d_dim):
        m = gt_mask[:, :, d] > 0.5
        z = torch.from_numpy(z_safe[:, :, d][m].astype(np.float32))
        y = torch.from_numpy(gt_quality[:, :, d][m].astype(np.float32))
        a = torch.ones(1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=50, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a * z + b, y)
            loss.backward()
            return loss

        opt.step(closure)
        a_out[d] = float(a.detach().clamp(0.05, 5.0).item())
        b_out[d] = float(b.detach().clamp(-5.0, 5.0).item())
    return a_out, b_out


def _apply_platt(z_safe, a, b):
    return _sigmoid(z_safe * a[None, None, :] + b[None, None, :])


def _unbias_ls(q_raw):
    q = q_raw.copy()
    for d in range(q.shape[-1]):
        if d != 3:
            q[..., d] = np.clip((q[..., d] - 0.02) / 0.96, 1e-4, 1.0)
    return q


def _spatial_smooth_q(q, traj, sigma):
    n = traj.shape[0]
    out = np.empty_like(q)
    inv_2s2 = 0.5 / (sigma * sigma)
    for i in range(n):
        t = traj[i]
        diff = t[:, None, :, :] - t[None, :, :, :]
        ade = np.linalg.norm(diff, axis=-1).mean(axis=-1)
        w = np.exp(-inv_2s2 * (ade * ade))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
        out[i] = w @ q[i]
    return out


def _score_rule(q, log_im, rel_log_im, cfg):
    w_nc = cfg.get('w_nc', 1.0)
    w_dac = cfg.get('w_dac', 1.0)
    ttc_w = cfg.get('ttc_w', 5.0)
    ep_w = cfg.get('ep_w', 5.0)
    comf_w = cfg.get('comf_w', 2.0)
    w_im = cfg.get('w_im', 0.01)
    corr_mode = cfg.get('corridor', 'abs4')
    w_corr = cfg.get('w_corr', 0.2)
    w_ddc = cfg.get('w_ddc', 1.0)
    ddc_guard = cfg.get('ddc_guard', None)

    if corr_mode == 'abs4':
        corr = np.minimum(log_im + 4.0, 0.0)
    elif corr_mode.startswith('rel'):
        corr = np.minimum(rel_log_im + float(corr_mode[3:]), 0.0)
    else:
        raise ValueError(corr_mode)

    inner = (ep_w * q[..., 3] + ttc_w * q[..., 2] + comf_w * q[..., 4]) / (ep_w + ttc_w + comf_w)
    sc = (
        w_nc * np.log(q[..., 0] + 1e-6)
        + w_dac * np.log(q[..., 1] + 1e-6)
        + np.log(inner + 1e-6)
        + w_im * log_im
        + w_corr * corr
    )
    if q.shape[-1] >= 6:
        log_ddc = np.log(q[..., 5] + 1e-6)
        if ddc_guard is not None:
            sc = sc + w_ddc * np.minimum(log_ddc + ddc_guard, 0.0)
        elif w_ddc != 0.0:
            sc = sc + w_ddc * log_ddc
    return sc


def _eval_val_choice(gt_quality, proxy_pdms, chosen):
    rows = np.arange(len(chosen))
    g = gt_quality[rows, chosen]
    return dict(
        proxy_pdms=float(proxy_pdms[rows, chosen].mean()),
        nc=float(g[:, 0].mean()),
        dac=float(g[:, 1].mean()),
        ttc=float(g[:, 2].mean()),
        ep=float(g[:, 3].mean()),
        comfort=float(g[:, 4].mean()),
        ddc=float(g[:, 5].mean()) if g.shape[1] >= 6 else 0.0,
    )


def _eval_test_choice(metrics, chosen, disp):
    rows = np.arange(len(chosen))
    m = metrics[rows, chosen]
    lengths = np.linalg.norm(disp, axis=-1).sum(axis=-1)
    res = {name: float(m[:, i].mean()) for i, name in enumerate(TEST_METRIC_NAMES)}
    res['mean_length_m'] = float(lengths[rows, chosen].mean())
    return res


def _extract_features(z_safe, z_im, disp, traj, l1_traj, platt_a, platt_b, nb_q_075=None):
    """Build strictly inference-available per-proposal features [N, 64, F]."""
    q_platt = _apply_platt(z_safe, platt_a, platt_b)
    if nb_q_075 is None:
        nb_q_075 = _spatial_smooth_q(q_platt, traj, 0.75)
    log_im = _log_softmax(z_im)
    p_im = np.exp(log_im)
    rel_log_im = log_im - log_im.max(axis=1, keepdims=True)
    entropy = -(p_im * log_im).sum(axis=1, keepdims=True)  # [N, 1]
    entropy_exp = np.broadcast_to(entropy, log_im.shape)

    lengths = np.linalg.norm(disp, axis=-1).sum(axis=-1)  # [N, 64]
    im_ref_len = (p_im * lengths).sum(axis=1, keepdims=True)
    len_ratio = np.clip(lengths / np.maximum(im_ref_len, 5.0), 0.2, 2.0)

    top1_idx = z_im.argmax(axis=1)
    top1_traj = traj[np.arange(len(traj)), top1_idx]  # [N, 8, 2]
    ade_to_im1 = np.linalg.norm(traj - top1_traj[:, None, :, :], axis=-1).mean(axis=-1)
    l2_l1 = np.linalg.norm(traj - l1_traj, axis=-1).mean(axis=-1)

    step_speeds = np.linalg.norm(disp, axis=-1) / 0.5  # [N, 64, 8]
    max_speed = step_speeds.max(axis=-1)
    accel = np.abs(np.diff(step_speeds, axis=-1)).max(axis=-1)

    q_mean = q_platt.mean(axis=1, keepdims=True)
    q_max = q_platt.max(axis=1, keepdims=True)
    feats = np.concatenate([
        z_safe,                        # 6
        q_platt,                       # 6
        q_platt - q_mean,              # 6
        q_platt - q_max,               # 6
        nb_q_075,                      # 6
        q_platt - nb_q_075,            # 6 (Winner's Curse optimism gap)
        log_im[..., None],             # 1
        rel_log_im[..., None],         # 1
        p_im[..., None],               # 1
        entropy_exp[..., None],        # 1
        (lengths / 20.0)[..., None],   # 1
        len_ratio[..., None],          # 1
        ade_to_im1[..., None],         # 1
        l2_l1[..., None],              # 1
        (max_speed / 15.0)[..., None], # 1
        (accel / 5.0)[..., None],      # 1
    ], axis=-1).astype(np.float32)     # Total F = 46
    return feats


class _LinearReranker(nn.Module):
    def __init__(self, f_dim):
        super().__init__()
        self.fc = nn.Linear(f_dim, 1)

    def forward(self, x):
        return self.fc(x)[..., 0]


class _MLPReranker(nn.Module):
    def __init__(self, f_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(f_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)[..., 0]


def _train_reranker_fold(x_tr, y_tr, x_va, kind='mlp', seed=0):
    torch.manual_seed(seed)
    mu = x_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(x_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    xt = torch.from_numpy((x_tr - mu) / sd)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy((x_va - mu) / sd)

    model = _LinearReranker(x_tr.shape[-1]) if kind == 'linear' else _MLPReranker(x_tr.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3 if kind == 'linear' else 1.5e-3, weight_decay=2e-2)
    epochs = 40 if kind == 'linear' else 30
    bs = 256
    n = xt.shape[0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            logits = model(xt[idx])
            probs = F.softmax(logits, dim=-1)
            # Maximize expected proxy PDMS directly
            loss = -(probs * yt[idx]).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        va_scores = model(xv).numpy()
    return model.state_dict(), mu.astype(np.float32), sd.astype(np.float32), va_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val-dir', type=Path, required=True)
    p.add_argument('--test-npz', type=Path, required=True)
    p.add_argument('--out-json', type=Path, required=True)
    p.add_argument('--out-models', type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    # === STAGE 1: STRICTLY navtrain-val ONLY (NEVER READS navtest) ===
    ep8_ema = np.load(args.val_dir / 'val_all64_ep8_ema.npz')
    z_safe = ep8_ema['z_safe']
    z_im = ep8_ema['z_im']
    disp = ep8_ema['layer_2_disp']
    traj = ep8_ema['layer_2_traj']
    l1_traj = ep8_ema['layer_1_traj']
    gt_q = ep8_ema['gt_quality']
    gt_m = ep8_ema['gt_mask']
    proxy = ep8_ema['proxy_pdms']
    log_names = ep8_ema['log_names']
    n_val = len(log_names)
    folds = _make_log_folds(log_names, k=5)

    q_raw = _sigmoid(z_safe)
    q_unb = _unbias_ls(q_raw)
    log_im = _log_softmax(z_im)
    rel_log_im = log_im - log_im.max(axis=1, keepdims=True)

    # 1A. Baseline & multi-checkpoint comparison on navtrain-val
    val_summary = {}
    base_cfg = dict(w_nc=1.0, w_dac=1.0, ttc_w=5.0, w_im=0.01, corridor='abs4', w_ddc=1.0, ddc_guard=None)
    base_sel = _score_rule(q_raw, log_im, rel_log_im, base_cfg).argmax(axis=1)
    val_summary['ep8_ema_expected_pdms'] = _eval_val_choice(gt_q, proxy, base_sel)
    val_summary['ep8_ema_oracle_proxy'] = _eval_val_choice(gt_q, proxy, proxy.argmax(axis=1))
    val_summary['ep8_ema_pure_im'] = _eval_val_choice(gt_q, proxy, z_im.argmax(axis=1))

    ckpt_ens = {}
    for extra in ('ep8_raw', 'ep7_ema'):
        ep_path = args.val_dir / f'val_all64_{extra}.npz'
        if ep_path.exists():
            d = np.load(ep_path)
            sel_e = _score_rule(_sigmoid(d['z_safe']), _log_softmax(d['z_im']),
                                _log_softmax(d['z_im']) - _log_softmax(d['z_im']).max(1, keepdims=True), base_cfg).argmax(1)
            ckpt_ens[f'{extra}_own'] = _eval_val_choice(d['gt_quality'], d['proxy_pdms'], sel_e)
            # Same-anchor logit ensemble using ep8_ema trajectories
            z_s_avg = 0.5 * (z_safe + d['z_safe'])
            z_i_avg = 0.5 * (z_im + d['z_im'])
            li_avg = _log_softmax(z_i_avg)
            sel_avg = _score_rule(_sigmoid(z_s_avg), li_avg, li_avg - li_avg.max(1, keepdims=True), base_cfg).argmax(1)
            ade_gap = float(np.linalg.norm(traj - d['layer_2_traj'], axis=-1).mean())
            r = _eval_val_choice(gt_q, proxy, sel_avg)
            r['mean_proposal_ade_gap_m'] = ade_gap
            ckpt_ens[f'ens_ep8_ema_{extra}'] = r

    # 1B. Method A: 5-fold log-grouped CV for Platt + Spatial Neighborhood + Rule Selection
    platt_oof = np.empty_like(q_raw)
    fold_platt = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        a_f, b_f = _fit_platt(z_safe[tr], gt_q[tr], gt_m[tr])
        fold_platt.append((a_f, b_f))
        platt_oof[va] = _apply_platt(z_safe[va], a_f, b_f)

    # Precompute spatial neighborhood smoothed q on val for speed
    nb_cache = {}
    for qname, qarr in (('raw', q_raw), ('unbiased', q_unb), ('platt', platt_oof)):
        for sigma in (0.5, 0.75):
            nb_cache[(qname, sigma)] = _spatial_smooth_q(qarr, traj, sigma)

    base_ddc = val_summary['ep8_ema_expected_pdms']['ddc']
    candidates = []
    for qname, qarr in (('raw', q_raw), ('unbiased', q_unb), ('platt', platt_oof)):
        for sigma, alpha in ((0.0, 0.0), (0.5, 0.25), (0.5, 0.5), (0.75, 0.25), (0.75, 0.4)):
            q_eff = qarr if sigma == 0.0 else (1.0 - alpha) * qarr + alpha * nb_cache[(qname, sigma)]
            for w_ddc, ddc_guard in ((1.0, None), (0.5, None), (0.25, None), (1.0, 0.1)):
                for corr in ('abs4', 'rel2.5'):
                    for w_im in (0.01, 0.03):
                        for w_nc, w_dac, ttc_w in ((1.0, 1.0, 5.0), (1.3, 1.0, 7.0), (1.0, 1.3, 5.0)):
                            rcfg = dict(
                                q_source=qname, sigma=sigma, alpha=alpha,
                                w_ddc=w_ddc, ddc_guard=ddc_guard, corridor=corr,
                                w_im=w_im, w_nc=w_nc, w_dac=w_dac, ttc_w=ttc_w,
                            )
                            sel = _score_rule(q_eff, log_im, rel_log_im, rcfg).argmax(axis=1)
                            m = _eval_val_choice(gt_q, proxy, sel)
                            if m['ddc'] >= base_ddc - 0.002:
                                candidates.append((m['proxy_pdms'], rcfg, m))
    candidates.sort(key=lambda x: x[0], reverse=True)
    best_rule_score, best_rule_cfg, best_rule_val = candidates[0]
    val_summary['method_a_best_rule_oof'] = dict(cfg=best_rule_cfg, **best_rule_val)

    # Fit full-val Platt parameters for frozen deployment
    platt_full_a, platt_full_b = _fit_platt(z_safe, gt_q, gt_m)

    # 1C. Method B: 5-fold log-grouped CV for Lightweight Frozen-Output Rerankers (Linear & MLP)
    val_feats = _extract_features(z_safe, z_im, disp, traj, l1_traj, platt_full_a, platt_full_b, nb_q_075=nb_cache[('platt', 0.75)])
    lin_models, mlp_models = [], []
    lin_oof_scores = np.empty((n_val, 64), dtype=np.float32)
    mlp_oof_scores = np.empty((n_val, 64), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        va = folds == f
        sd_l, mu_l, st_l, sc_l = _train_reranker_fold(val_feats[tr], proxy[tr], val_feats[va], kind='linear', seed=f)
        lin_models.append(dict(state=sd_l, mu=mu_l, sd=st_l))
        lin_oof_scores[va] = sc_l
        sd_m, mu_m, st_m, sc_m = _train_reranker_fold(val_feats[tr], proxy[tr], val_feats[va], kind='mlp', seed=100 + f)
        mlp_models.append(dict(state=sd_m, mu=mu_m, sd=st_m))
        mlp_oof_scores[va] = sc_m

    val_summary['method_b_linear_oof'] = _eval_val_choice(gt_q, proxy, lin_oof_scores.argmax(axis=1))
    val_summary['method_b_mlp_oof'] = _eval_val_choice(gt_q, proxy, mlp_oof_scores.argmax(axis=1))

    # Save frozen models & parameters before touching navtest
    args.out_models.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            platt_a=platt_full_a,
            platt_b=platt_full_b,
            best_rule_cfg=best_rule_cfg,
            linear_folds=lin_models,
            mlp_folds=mlp_models,
        ),
        args.out_models,
    )

    # === STAGE 2: SINGLE FROZEN EVALUATION ON navtest (all64_pdm_table.npz) ===
    test = np.load(args.test_npz)
    t_metrics = test['metrics']
    t_zsafe = test['z_safe']
    t_zim = test['z_im']
    t_disp = test['layer_2_disp']
    t_traj = test['poses64'][..., :2]
    t_l1 = test['layer_1_traj']

    t_q_raw = _sigmoid(t_zsafe)
    t_q_unb = _unbias_ls(t_q_raw)
    t_q_platt = _apply_platt(t_zsafe, platt_full_a, platt_full_b)
    t_lim = _log_softmax(t_zim)
    t_rlim = t_lim - t_lim.max(axis=1, keepdims=True)

    test_results = {}
    chosen_map = {}

    # Baseline
    sel_base = _score_rule(t_q_raw, t_lim, t_rlim, base_cfg).argmax(axis=1)
    test_results['expected_pdms_baseline'] = _eval_test_choice(t_metrics, sel_base, t_disp)
    chosen_map['expected_pdms_baseline'] = sel_base

    # Method A (frozen CV-best rule)
    q_src = {'raw': t_q_raw, 'unbiased': t_q_unb, 'platt': t_q_platt}[best_rule_cfg['q_source']]
    if best_rule_cfg['sigma'] > 0.0:
        t_nb = _spatial_smooth_q(q_src, t_traj, best_rule_cfg['sigma'])
        q_eff = (1.0 - best_rule_cfg['alpha']) * q_src + best_rule_cfg['alpha'] * t_nb
    else:
        q_eff = q_src
    sel_a = _score_rule(q_eff, t_lim, t_rlim, best_rule_cfg).argmax(axis=1)
    test_results['method_a_val_calibrated_rule'] = _eval_test_choice(t_metrics, sel_a, t_disp)
    chosen_map['method_a_val_calibrated_rule'] = sel_a

    # Method B (5-fold ensemble on navtest)
    t_nb_075 = _spatial_smooth_q(t_q_platt, t_traj, 0.75)
    t_feats = _extract_features(t_zsafe, t_zim, t_disp, t_traj, t_l1, platt_full_a, platt_full_b, nb_q_075=t_nb_075)
    for label, folds_list, cls in (('method_b_linear_ens', lin_models, _LinearReranker), ('method_b_mlp_ens', mlp_models, _MLPReranker)):
        sc_sum = np.zeros((len(t_feats), 64), dtype=np.float32)
        for fm in folds_list:
            m = cls(t_feats.shape[-1])
            m.load_state_dict(fm['state'])
            m.eval()
            with torch.no_grad():
                xt = torch.from_numpy((t_feats - fm['mu']) / fm['sd'])
                sc_sum += m(xt).numpy()
        sel_b = (sc_sum / len(folds_list)).argmax(axis=1)
        test_results[label] = _eval_test_choice(t_metrics, sel_b, t_disp)
        chosen_map[label] = sel_b

    # Save chosen indices for official pdm_score verification
    np.savez(args.out_models.with_suffix('.chosen.npz'), tokens=test['tokens'], **chosen_map)

    out = dict(
        zero_navtest_fitting=True,
        val_samples=int(n_val),
        val_unique_logs=int(len(set(log_names.tolist()))),
        platt_full=dict(a=platt_full_a.tolist(), b=platt_full_b.tolist()),
        val_summary=val_summary,
        val_checkpoint_ensemble=ckpt_ens,
        navtest_frozen_results=test_results,
        seconds=time.perf_counter() - t0,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
