"""Fixed FP32 losses, official cache order NC/DAC/EP/TTC/Comfort."""
import torch
from torch.nn import functional as F

from .navsim_listwise_scorer import listwise_score


def imitation_target(ade, sigma=.5):
    return F.softmax(-ade.float().square() / (2 * sigma ** 2), -1)


def listwise_losses(output, metrics, ade, tau_gt=.1, tau_s=.1, sigma=.5):
    if metrics.shape[-1] != 7:
        raise ValueError('Expected official NC,DAC,EP,TTC,Comfort,DDC,PDMS cache')
    z_sub, z_im = output['z_sub'].float(), output['z_im'].float()
    score = listwise_score(z_sub, z_im)
    sub = F.binary_cross_entropy_with_logits(z_sub, metrics[..., :5].float())
    gt_log = F.log_softmax(metrics[..., 6].float() / tau_gt, -1)
    pred_log = F.log_softmax(score / tau_s, -1)
    rank = (gt_log.exp() * (gt_log - pred_log)).sum(-1).mean()
    im = -(imitation_target(ade, sigma) * F.log_softmax(z_im, -1)).sum(-1).mean()
    return dict(sub=sub, rank=rank, im=im, total=sub + rank + im)


def loss_gradients(loss, parameters):
    """Flatten all new parameters, including zeros for unused branch parameters."""
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(parameters, grads)])
