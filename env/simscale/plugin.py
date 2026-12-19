"""Model-agnostic SimScale mixed-training plugin: config-driven dataset, DDP batch sampler & masked loss."""

import math
from typing import Callable, Optional

import torch
from torch.utils.data import Sampler

from . import loss as sim_loss
from . import mixed as sim_mixed


def simscale_cfg(cfg: dict) -> Optional[dict]:
    sc = cfg.get("simscale")
    if not sc or not sc.get("enabled", False):
        return None
    if sc.get("syn_imi", False) is not False:
        raise ValueError("SimScale imitation supervision must remain disabled (syn_imi=False)")
    return sc


class MixedDDPBatchSampler(Sampler):
    """Deterministic DDP batch sampler with fixed real:synthetic ratio per rank per step.

    Guarantees every rank sees both real and synthetic samples on every step,
    preventing static_graph DDP branch divergence and controlling oversampling ratio.
    """

    def __init__(
        self,
        n_real: int,
        n_syn: int,
        per_device_batch: int,
        syn_per_batch: int,
        world_size: int,
        rank: int,
        seed: int = 0,
    ):
        if n_real <= 0 or n_syn <= 0:
            raise ValueError(f"Require positive real/syn counts, got {n_real}/{n_syn}")
        if not (0 < syn_per_batch < per_device_batch):
            raise ValueError(f"syn_per_batch={syn_per_batch} must be in (0, {per_device_batch})")
        self.n_real = int(n_real)
        self.n_syn = int(n_syn)
        self.per_device_batch = int(per_device_batch)
        self.syn_per_batch = int(syn_per_batch)
        self.real_per_batch = self.per_device_batch - self.syn_per_batch
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_batches = self.n_real // (self.real_per_batch * self.world_size)
        if self.num_batches <= 0:
            raise ValueError("Not enough real samples for one global batch")

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + 10007 * self.epoch)

        real_total = self.num_batches * self.real_per_batch * self.world_size
        real_perm = torch.randperm(self.n_real, generator=g)[:real_total].tolist()
        real_mine = real_perm[self.rank :: self.world_size]

        syn_total = self.num_batches * self.syn_per_batch * self.world_size
        reps = math.ceil(syn_total / self.n_syn)
        syn_pool = []
        for r in range(reps):
            gs = torch.Generator()
            gs.manual_seed(self.seed + 10007 * self.epoch + 997 * (r + 1))
            syn_pool.extend((torch.randperm(self.n_syn, generator=gs) + self.n_real).tolist())
        syn_mine = syn_pool[:syn_total][self.rank :: self.world_size]

        r_step = self.real_per_batch
        s_step = self.syn_per_batch
        for i in range(self.num_batches):
            batch = real_mine[i * r_step : (i + 1) * r_step] + syn_mine[i * s_step : (i + 1) * s_step]
            yield batch


def wrap_dataset(
    real_dataset,
    cfg: dict,
    *,
    transform: Optional[Callable] = None,
    empty_labels: Optional[Callable] = None,
):
    """Wrap a NAVSIM train dataset with configured SimScale shards if enabled."""
    sc = simscale_cfg(cfg)
    if sc is None:
        return real_dataset, len(real_dataset), 0
    shards = list(sc["shards"])
    if not shards:
        raise ValueError("simscale.enabled=True requires non-empty shards list")
    kwargs = dict(
        filter_anomalies=bool(sc.get("filter_anomalies", False)),
        verify_sha=bool(sc.get("verify_sha", False)),
    )
    if transform is not None:
        kwargs["transform"] = transform
    if empty_labels is not None:
        kwargs["empty_labels"] = empty_labels
    ds = sim_mixed.mixed(real_dataset, cfg["manifests"], shards, **kwargs)
    n_real = len(real_dataset)
    n_syn = len(ds) - n_real
    return ds, n_real, n_syn


def make_batch_sampler(
    n_real: int,
    n_syn: int,
    cfg: dict,
    world_size: int,
    rank: int,
):
    sc = simscale_cfg(cfg)
    if sc is None:
        return None
    return MixedDDPBatchSampler(
        n_real=n_real,
        n_syn=n_syn,
        per_device_batch=int(cfg["per_device_batch_size"]),
        syn_per_batch=int(sc.get("syn_per_batch", 1)),
        world_size=world_size,
        rank=rank,
        seed=int(cfg.get("seed", 0)),
    )


def training_forward(net, batch, labels, weights, cfg: dict, *, amp_bf16: bool = False):
    """Run model forward + SimScale masked losses (supports V4 FP32 and V4-L BF16)."""
    sc = simscale_cfg(cfg)
    if sc is None:
        raise ValueError("training_forward called without simscale.enabled=True")
    model = getattr(net, "module", net)
    device_type = "cuda" if next(model.parameters()).is_cuda else "cpu"
    use_amp = bool(amp_bf16 and device_type == "cuda")
    third_target = sc.get("third_target", "headway")
    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling

    with DeterministicSampling():
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
            pred = net(batch, return_details=True)
        losses = sim_loss.masked_losses(
            model,
            pred,
            labels,
            batch["ego_status"],
            syn_imi=False,
            third_target=third_target,
        )
        total = sum(losses[k] * float(v) for k, v in weights.items())
    return total, losses, pred
