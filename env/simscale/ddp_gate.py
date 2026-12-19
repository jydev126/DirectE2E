"""8x5090 100-step DDP gate for the model-agnostic SimScale plugin (verified with V4)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

if Path(sys.prefix).name == ".venv-5090":
    _root = Path(sys.prefix).parent
    _v = _root / "work_dirs/cuda5090/v4"
    _nav = _root / "work_dirs/navsim_runtime"
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", str(_nav / "navsim"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", "/dataset/yjy/navsim")
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(_root / "work_dirs/simscale_check/maps"))
    _paths = [_v / "native", _v / "devkit", _v / "packages", _root, Path(os.environ["NAVSIM_DEVKIT_ROOT"]), _nav / "nuplan"]
    sys.path[:0] = list(map(str, _paths))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from env.e2e.v4_1.data import collate

from env.e2e.v4_data import V4Dataset
from env.e2e.v4_runtime import build, read
from env.simscale.plugin import make_batch_sampler, training_forward, wrap_dataset


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/e2e/navsim_v4_kinematic.json"))
    p.add_argument("--out", type=Path, default=Path("work_dirs/simscale_check/v4_ddp_gate100"))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--syn-per-batch", type=int, default=1)
    p.add_argument(
        "--shards",
        nargs="+",
        default=["recovery0-hist-000", "recovery0-hist-001", "recovery0-hist-002"],
    )
    args = p.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cfg = read(str(args.config))
    # Use 5090 local sqlite index and enable SimScale plugin
    cfg["per_device_batch_size"] = 4
    cfg["global_batch_size"] = 4 * world
    cfg["simscale"] = dict(
        enabled=True,
        shards=list(args.shards),
        syn_per_batch=args.syn_per_batch,
        filter_anomalies=False,
        syn_imi=False,
        third_target="headway",
    )

    torch.manual_seed(int(cfg.get("seed", 0)))
    np.random.seed(int(cfg.get("seed", 0)))
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("tf32_matmul", True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get("tf32_cudnn", True))

    real_ds = V4Dataset(cfg, "train")
    ds, n_real, n_syn = wrap_dataset(real_ds, cfg)
    batch_sampler = make_batch_sampler(n_real, n_syn, cfg, world, rank)
    batch_sampler.set_epoch(0)
    loader = DataLoader(
        ds,
        collate_fn=collate,
        batch_sampler=batch_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
    )

    backbone_ckpt = next(Path("ckpts").glob("cascade*.pth"))
    model = build(cfg, backbone_ckpt).to(device)
    ddp = DDP(model, device_ids=[local_rank], static_graph=True)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("img_backbone.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("img_backbone.")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["backbone_lr"])},
            {"params": other_params, "lr": float(cfg["lr"])},
        ],
        weight_decay=float(cfg["weight_decay"]),
    )

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"[SimScale DDP Gate] world={world} n_real={n_real} n_syn={n_syn} "
            f"per_gpu=4 (syn={args.syn_per_batch}) steps={args.steps}",
            flush=True,
        )

    weights = cfg["loss_weights"]
    grad_clip = float(cfg.get("grad_clip", 35.0))
    history = []
    step_times = []
    torch.cuda.reset_peak_memory_stats(device)

    for step, (batch, labels) in enumerate(loader, 1):
        if step > args.steps:
            break
        t0 = time.perf_counter()
        batch = to_device(batch, device)
        labels = to_device(labels, device)

        # Verify strict real:syn ratio and depth_valid/is_synthetic mutual exclusion
        syn = labels["is_synthetic"]
        dval = labels["depth_valid"]
        assert int(syn.sum().item()) == args.syn_per_batch, f"Unexpected syn count: {syn.tolist()}"
        assert not (syn & dval).any(), "Overlap between is_synthetic and depth_valid"

        opt.zero_grad(set_to_none=True)
        total, losses, _ = training_forward(ddp, batch, labels, weights, cfg, amp_bf16=False)
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite total loss at step {step} rank {rank}: {total}")
        total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(ddp.parameters(), grad_clip).item())
        if not np.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm at step {step} rank {rank}: {grad_norm}")
        opt.step()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_times.append(dt)

        row = dict(
            step=step,
            total=float(total.item()),
            depth=float(losses["depth"].item()),
            rec=float(losses["rec"].item()),
            road=float(losses["road"].item()),
            veh=float(losses["veh"].item()),
            smooth=float(losses["smooth"].item()),
            scorer=float(losses["scorer"].item()),
            grad_norm=grad_norm,
            dt_s=round(dt, 4),
        )
        history.append(row)
        if rank == 0 and (step == 1 or step % 10 == 0 or step == args.steps):
            print(
                f"step {step:3d}/{args.steps} total={row['total']:.4f} depth={row['depth']:.4f} "
                f"road={row['road']:.4f} veh={row['veh']:.4f} scorer={row['scorer']:.4f} "
                f"grad={row['grad_norm']:.2f} dt={row['dt_s']:.3f}s",
                flush=True,
            )

    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    peak_t = torch.tensor([peak_alloc_gib, peak_res_gib], device=device)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)

    if rank == 0:
        first20 = float(np.mean([r["total"] for r in history[:20]]))
        last20 = float(np.mean([r["total"] for r in history[-20:]]))
        med_dt = float(np.median(step_times[10:])) if len(step_times) > 10 else float(np.median(step_times))
        summary = dict(
            status="PASS",
            world_size=world,
            steps=len(history),
            n_real=n_real,
            n_syn=n_syn,
            syn_per_batch=args.syn_per_batch,
            static_graph=True,
            first20_total=round(first20, 4),
            last20_total=round(last20, 4),
            first20_depth=round(float(np.mean([r["depth"] for r in history[:20]])), 4),
            last20_depth=round(float(np.mean([r["depth"] for r in history[-20:]])), 4),
            median_step_s=round(med_dt, 4),
            peak_alloc_gib=round(float(peak_t[0].item()), 3),
            peak_reserved_gib=round(float(peak_t[1].item()), 3),
        )
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with (args.out / "steps.jsonl").open("w") as f:
            for r in history:
                f.write(json.dumps(r) + "\n")
        print("\n=== SIMSCALE DDP GATE SUMMARY ===", json.dumps(summary, indent=2), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
