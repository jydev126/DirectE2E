"""Offline physical-cliff (gamma, m_offset) evaluation and calibration for V4-B.

Reads saved candidates.npz (and optional official.npz) without retraining,
supports CLI overrides for --gamma / --m-offset and grid calibration over
gamma in [4, 6, 8, 10] and m_offset in [0.0, 0.1, 0.2, 0.3].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def _logsigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return -np.logaddexp(0.0, -x)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(axis=-1, keepdims=True))


def rescore(
    cand: dict[str, np.ndarray],
    gamma: float,
    m_offset: float,
    alpha_road: float = 1.5,
    alpha_col: float = 1.5,
    alpha_hw: float = 0.5,
    w_im: float = 0.1,
    w_prog: float = 0.0,
    w_jerk: float = 0.02,
) -> np.ndarray:
    """Recompute trajectory selection indices [N] for given (gamma, m_offset)."""
    M_hat = cand['road_M_hat'].astype(np.float64)  # [N, 64]
    # Each grid point gets a fresh road logit. Never mutate the cached default.
    z_safe = cand['z_safe'].astype(np.float64, copy=True)
    z_safe[..., 0] = gamma * (M_hat - m_offset)
    log_road, log_col, log_hw = np.moveaxis(_logsigmoid(z_safe), -1, 0)
    log_im = _log_softmax(cand['z_im'])
    jerk = cand['jerk_norm'].astype(np.float64)
    prog = cand['progress'].astype(np.float64)
    score = (
        alpha_road * log_road
        + alpha_col * log_col
        + alpha_hw * log_hw
        - w_jerk * jerk
        + w_im * log_im
        + w_prog * prog
    )
    return score.argmax(axis=-1)


def summarize_selection(cand: dict[str, np.ndarray], sel: np.ndarray, official: np.ndarray | None = None) -> dict:
    rows = np.arange(len(sel))
    y_sel = cand['y'][rows, sel]  # [N, 3]: yr, yc, yh
    ade_sel = cand['ade'][rows, sel]
    out = dict(
        frames=int(len(sel)),
        geom_road_safe=float(y_sel[:, 0].mean()),
        geom_col_safe=float(y_sel[:, 1].mean()),
        geom_hw_safe=float(y_sel[:, 2].mean()),
        geom_road_col_safe=float(((y_sel[:, 0] > 0.5) & (y_sel[:, 1] > 0.5)).mean()),
        ade=float(ade_sel.mean()),
    )
    if official is not None:
        names = ('NC', 'DAC', 'EP', 'TTC', 'Comfort', 'DDC', 'PDMS')
        m_sel = official[rows, sel].astype(np.float64)
        out['official'] = dict(zip(names, m_sel.mean(axis=0).tolist()))
        out['zero_pdms_frames'] = int((m_sel[:, 6] == 0.0).sum())
        out['zero_dac_frames'] = int((m_sel[:, 1] == 0.0).sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path, required=True)
    p.add_argument('--official', type=Path, default=None)
    p.add_argument('--gamma', type=float, default=6.0)
    p.add_argument('--m-offset', type=float, default=0.20)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()

    with np.load(args.candidates) as f:
        cand = dict(f)
    official = None
    if args.official is not None and args.official.exists():
        with np.load(args.official) as f:
            official = f['metrics']

    default_sel = rescore(cand, gamma=args.gamma, m_offset=args.m_offset)
    report = dict(
        default_params=dict(gamma=args.gamma, m_offset=args.m_offset),
        default_metrics=summarize_selection(cand, default_sel, official),
    )

    if args.calibrate:
        gammas = [4.0, 6.0, 8.0, 10.0]
        offsets = [0.0, 0.1, 0.2, 0.3]
        grid_results = []
        for g in gammas:
            for m in offsets:
                sel = rescore(cand, gamma=g, m_offset=m)
                met = summarize_selection(cand, sel, official)
                grid_results.append(dict(gamma=g, m_offset=m, **met))
        key_fn = (
            (lambda r: r['official']['PDMS'])
            if official is not None
            else (lambda r: r['geom_road_col_safe'])
        )
        best = max(grid_results, key=key_fn)
        report['calibrated_best'] = best
        report['grid'] = grid_results

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')


if __name__ == '__main__':
    main()
