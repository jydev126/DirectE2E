"""Lightweight EMA validation. Preserve the exact same candidates for later official scoring."""
from pathlib import Path
import numpy as np
from env.e2e.v3_val import auc, geometric_summary


def validate(model, loader, device, epoch, out, weight_sha, manifest_sha):
    import torch
    import torch.distributed as dist
    from env.e2e.v4_runtime import move
    from env.e2e.v3_data import save, sha
    from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import geometric_targets
    model.eval()
    rank, world = dist.get_rank(), dist.get_world_size()
    path = Path(out) / f'epoch_{epoch}'
    path.mkdir(parents=True, exist_ok=True)
    if (path/'geometry.json').exists() or (path/'candidates.npz').exists():
        raise FileExistsError('V4 validation export already exists')
    buffers = []
    with torch.no_grad():
        for batch in loader:
            x, y = move(batch, device)
            pred = model(x, return_details=True)
            poses = pred['layers'][-1]['poses']
            safe = geometric_targets(pred['layers'][-1], y, x['ego_status'])
            ade = (poses[..., :2] - y['target'][:, None, :, :2]).norm(dim=-1).mean(-1)
            data = dict(index=y['index'], z_control=pred['layers'][-1]['z'], poses=poses, ego=x['ego_status'], y=safe, ade=ade)
            data.update({k:pred[k] for k in ('selected','z_safe','z_im','fixed','log_im','progress','score','jerk_norm')})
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
