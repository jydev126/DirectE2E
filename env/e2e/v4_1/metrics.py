"""V4.1 validation statistics. R=-1 is unobserved."""
import numpy as np
from scipy.stats import rankdata


def auc(z, y):
    """Positive = safe. Average over mixed frames, half credit for ties."""
    def values(scores, labels):
        observed = labels >= 0
        labels = labels > 0
        n = labels.sum(1)
        m = observed.sum(1) - n
        valid = (n > 0) & (m > 0)
        if not valid.any():
            return None, 0
        # Place unobserved candidates after all finite predictions.
        ranks = rankdata(np.where(observed[valid], scores[valid], np.inf), axis=1, method='average')
        u = (ranks * labels[valid]).sum(1) - n[valid] * (n[valid] + 1) / 2
        return float((u / (n[valid] * m[valid])).mean()), int(valid.sum())
    frame, mixed = values(z, y)
    return dict(frame=frame, mixed=mixed, global_auc=values(z.reshape(1, -1), y.reshape(1, -1))[0])


def geometric_summary(v):
    labels = v['y']
    safe = labels > 0
    observed = labels[..., 0] >= 0
    row = np.arange(len(safe))
    sel = v['selected']
    xy = v['poses'][..., :2]
    ok = safe.all(-1)
    rc = safe[..., :2].all(-1)
    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else None
    def failure(channel):
        values = labels[...,channel]
        return 1. - float(values[values>=0].mean()) if (values>=0).any() else None
    chosen = observed[row,sel]
    return dict(frames=len(row), candidates=int(ok.size), all_safe=mean(ok,observed),
                road_col_safe=mean(rc,observed), selected_safe=mean(ok[row,sel],chosen),
                selected_road_col_safe=mean(rc[row,sel],chosen), road_unknown=int((~observed).sum()),
                selected_ADE=float(v['ade'][row, sel].mean()), minADE=float(v['ade'].min(1).mean()),
                all_ADE=float(v['ade'].mean()), diversity_m2=float(xy.var(1).sum(-1).mean()),
                failure=dict(zip(('road','col','hw'), map(failure, range(3)))),
                auc={name: auc(v['z_safe'][..., i], labels[..., i]) for i,name in enumerate(('road','col','hw'))})
