"""8x RTX 5090 NCCL training script for V4-L (BF16 visual + FP32 planner/scorer/losses, EMA)."""
import copy
import os
import time
from datetime import timedelta
from pathlib import Path

from env.e2e.v4l_runtime import build_model, build_optimizer, load_config, training_forward_v4l
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from env.e2e.v3_data import read, save, sha
from env.e2e.v4b_runtime import move, setup_5090
from env.e2e.v4b_train import epoch_indices, lr_factor, update_ema
from env.e2e.v4l_data import V4LDataset
from env.e2e.v4l_val import ValImagesV4L, validate_v4l


def main():
    cfg = load_config()
    out_dir = Path(cfg['work_dir']) / 'train'
    gate = read(out_dir.parent / 'gate_100/summary.json')
    assert gate['passed'] and gate['updates'] == 100 and gate['max_peak_alloc_gib'] < 30
    assert not (out_dir / 'epoch_1.pth').exists()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world_size > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))

    setup_5090(cfg['deterministic'], cfg['tf32_matmul'], cfg['seed'] + rank)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        save(out_dir / 'config.json', cfg)

    dataset = V4LDataset(cfg, 'train')
    val_dataset = ValImagesV4L(cfg, 'val')
    val_epochs = set(int(e) for e in cfg.get('val_epochs', []))
    best_pdms = -1.0
    curve = []
    model = build_model(cfg, load_pretrained=True).to(device)
    ddp_model = (
        DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False, static_graph=True)
        if world_size > 1 else model
    )
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = build_optimizer(model, cfg)

    per_bs = int(cfg['per_device_batch_size'])
    global_bs = int(cfg['global_batch_size'])
    assert per_bs * world_size == global_bs, f'{per_bs}*{world_size} != {global_bs}'

    steps_per_epoch = (len(dataset) + global_bs - 1) // global_bs
    total_steps = steps_per_epoch * int(cfg['epochs'])
    global_step = 0

    for epoch in range(1, int(cfg['epochs']) + 1):
        rank_indices = epoch_indices(len(dataset), epoch, rank, world_size, per_bs)
        loader = DataLoader(
            Subset(dataset, rank_indices),
            batch_size=per_bs,
            shuffle=False,
            num_workers=int(cfg['workers']),
            prefetch_factor=int(cfg['prefetch_factor']),
            pin_memory=True,
            drop_last=True,
        )
        ddp_model.train()
        t0 = time.perf_counter()
        for step, (batch, labels) in enumerate(loader, 1):
            global_step += 1
            lr_scale = lr_factor(global_step - 1, total_steps, cfg)
            opt.param_groups[0]['lr'] = float(cfg['backbone_lr']) * lr_scale
            opt.param_groups[-1]['lr'] = float(cfg['lr']) * lr_scale

            batch, labels = move([batch, labels], device)
            opt.zero_grad(set_to_none=True)
            total, losses, _ = training_forward_v4l(
                ddp_model, batch, labels, cfg['loss_weights'], amp_bf16=cfg.get('amp_bf16', True),
            )
            assert torch.isfinite(total), global_step
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg['grad_clip']), error_if_nonfinite=True)
            opt.step()
            update_ema(ema, model, float(cfg['ema_decay']))

            if rank == 0 and (step % 50 == 0 or step == 1):
                dt = time.perf_counter() - t0
                parts = ' '.join(f'{k}={float(v):.4f}' for k, v in losses.items())
                print(
                    f'[V4-L ep{epoch} {step}/{len(loader)} g{global_step}] '
                    f'loss={float(total):.4f} {parts} gnorm={float(grad_norm):.2f} '
                    f'dt={dt / step:.2f}s/it',
                    flush=True,
                )

        if rank == 0:
            ckpt_path = out_dir / f'epoch_{epoch}.pth'
            tmp_path = out_dir / f'epoch_{epoch}.pth.tmp'
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'config': cfg,
                'model': model.state_dict(),
                'ema': ema.state_dict(),
                'optimizer': opt.state_dict(),
            }, tmp_path)
            tmp_path.replace(ckpt_path)
            ckpt_digest = sha(ckpt_path)
            print(f'[V4-L] Saved {ckpt_path}', flush=True)
        else:
            ckpt_digest = ''
        if world_size > 1:
            dist.barrier()

        if epoch in val_epochs:
            for buf in ema.buffers():
                if world_size > 1:
                    dist.broadcast(buf, 0)
            metrics = validate_v4l(
                ema, val_dataset, device, cfg['eval_dir'], f'epoch_{epoch}',
                ckpt_sha=ckpt_digest, amp_bf16=cfg.get('amp_bf16', True),
                batch_size=per_bs, workers=int(cfg['workers']),
            )
            if rank == 0:
                pdms = float(metrics['val_score'])
                assert np.isfinite(pdms)
                curve.append(dict(epoch=epoch, step=global_step, pdms=pdms, checkpoint_sha256=ckpt_digest))
                save(out_dir / 'curve.json', curve)
                print(f'[V4-L val ep{epoch}] PDMS={pdms:.6f}', flush=True)
                if pdms > best_pdms:
                    best_pdms = pdms
                    best_link = out_dir / 'best.pth'
                    if best_link.exists() or best_link.is_symlink():
                        best_link.unlink()
                    best_link.symlink_to(f'epoch_{epoch}.pth')
                    save(out_dir / 'best.json', dict(epoch=epoch, step=global_step, pdms=pdms, checkpoint_sha256=ckpt_digest))
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
