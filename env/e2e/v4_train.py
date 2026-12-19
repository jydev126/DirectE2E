"""NAVSIM V4.1 GT training entry. Shared helpers remain importable."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('v', 'train')
    raise SystemExit(0)

import torch,math
import torch.distributed as dist
from env.e2e.v4_gate import KEYS


def epoch_indices(n, epoch, rank, world=4, batch=8):
    # Cover every training frame. Pad only the final global batch with 11 shuffled frames.
    order = torch.randperm(n, generator=torch.Generator().manual_seed(epoch)).tolist()
    order += order[:(-n) % (world * batch)]
    return order[rank::world]


def norms(parts, out):
    squared = []
    for k in KEYS:
        # Depth is upstream of F_bev. Its shared activation is the current sweep depth distribution.
        activation = out['depth' if k == 'depth' else 'bev']
        grad, = torch.autograd.grad(parts[k], activation, retain_graph=True)
        squared.append(grad.detach().square().sum())
    value = torch.stack(squared)
    dist.all_reduce(value)
    result = value.sqrt() / dist.get_world_size()
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite branch gradient')
    return dict(zip(KEYS, result.tolist()))


def rate(step, total, cfg):
    warm = cfg['warmup_steps']
    low = cfg['minimum_lr_ratio']
    if step < warm:
        return (step+1)/warm
    return low + (1.-low)*(1.+math.cos(math.pi*(step-warm)/(total-warm-1)))/2.
