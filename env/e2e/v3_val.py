"""Lightweight EMA validation. Preserve the exact same candidates for later official scoring."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


def auc(z, y):
    """Positive = safe. Average over mixed frames, half credit for ties."""
    def values(scores, labels):
        n = labels.sum(1)
        m = labels.shape[1] - n
        valid = (n > 0) & (m > 0)
        if not valid.any():
            return None, 0
        ranks = rankdata(scores[valid], axis=1, method='average')
        u = (ranks * labels[valid]).sum(1) - n[valid] * (n[valid] + 1) / 2
        return float((u / (n[valid] * m[valid])).mean()), int(valid.sum())
    frame, mixed = values(z, y)
    return dict(frame=frame, mixed=mixed, global_auc=values(z.reshape(1, -1), y.reshape(1, -1))[0])


def geometric_summary(v):
    safe = v['y'].astype(bool)
    row = np.arange(len(safe))
    sel = v['selected']
    xy = v['poses'][..., :2]
    ok = safe.all(-1)
    return dict(frames=len(row), candidates=int(ok.size), all_safe=float(ok.mean()),
                road_col_safe=float(safe[..., :2].all(-1).mean()), selected_safe=float(ok[row, sel].mean()),
                selected_road_col_safe=float(safe[row, sel, :2].all(-1).mean()),
                selected_ADE=float(v['ade'][row, sel].mean()), minADE=float(v['ade'].min(1).mean()),
                all_ADE=float(v['ade'].mean()), diversity_m2=float(xy.var(1).sum(-1).mean()),
                failure=dict(zip(('road','col','hw'), (1. - safe.mean((0, 1))).tolist())),
                auc={name: auc(v['z_safe'][..., i], safe[..., i]) for i,name in enumerate(('road','col','hw'))})


def validate(model, loader, device, epoch, out, weight_sha, manifest_sha):
    import torch
    import torch.distributed as dist
    from env.e2e.v3_runtime import move
    from env.e2e.v3_data import save, sha
    from mmdet3d.models.fbbev.planner_head.physical_potential_losses import geometric_targets
    model.eval()
    rank, world = dist.get_rank(), dist.get_world_size()
    path = Path(out) / f'epoch_{epoch}'
    path.mkdir(parents=True, exist_ok=True)
    buffers = []
    with torch.no_grad():
        for batch in loader:
            x, y = move(batch, device)
            pred = model(x, return_details=True)
            poses = pred['layers'][-1]['poses']
            safe = geometric_targets(poses, y, x['ego_status'])
            ade = (poses[..., :2] - y['target'][:, None, :, :2]).norm(dim=-1).mean(-1)
            data = dict(index=y['index'], poses=poses, ego=x['ego_status'], y=safe, ade=ade)
            data.update({k:pred[k] for k in ('selected','z_safe','z_im','fixed','log_im','progress','score')})
            buffers.append({k:v.cpu().numpy() for k,v in data.items()})
    parts = {k:np.concatenate([r[k] for r in buffers]) for k in buffers[0]}
    if not all(np.isfinite(a).all() for a in parts.values()):
        raise FloatingPointError('Nonfinite val predictions')
    np.savez(path / f'rank{rank}.npz', **parts)
    dist.barrier()
    summary = None
    if rank == 0:
        shards = []
        for i in range(world):
            with np.load(path / f'rank{i}.npz') as data:
                shards.append(dict(data))
        v = {k: np.concatenate([s[k] for s in shards]) for k in parts}
        order = v['index'].argsort()
        v = {k:a[order] for k,a in v.items()}
        assert np.array_equal(v['index'], np.arange(18179))
        assert np.array_equal(v['score'].argmax(1), v['selected'])
        assert v['poses'].shape == (18179, 64, 8, 3)
        np.savez(path / 'candidates.npz', tokens=np.asarray(loader.dataset.tokens), **v)
        summary = dict(epoch=epoch, checkpoint_sha256=weight_sha, manifest_sha256=manifest_sha,
                       candidates_sha256=sha(path/'candidates.npz'), **geometric_summary(v))
        save(path / 'geometry.json', summary)
        for i in range(world):
            (path / f'rank{i}.npz').unlink()
    dist.barrier()
    return summary
