"""12-epoch NCCL training for V4-A BN-fixed frozen ConvNeXt-Small (EMA + drop_count>=2 early stop)."""
import copy
import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.v3_data import read, save, sha
from env.e2e.v4_gate import KEYS
from env.e2e.v4_runtime import move, setup, training_forward
from env.e2e.v4_train import epoch_indices, rate
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_gate import norm
from env.e2e.v4a_runtime import build, config, optimizer
from env.e2e.v4a_validate import ValImages, atomic_checkpoint
from env.e2e.v5a_val import update_curve
from env.navsim.device_guard import verify_device_nodes
from env.navsim.train import update_ema
from env.navsim.training_monitor import TrainingMonitor

OUT = Path('work_dirs/e2e/navsim_v4a_bnfix_frozen/train')
EVAL_DIR = Path('eval_results/e2e/navsim_v4a_bnfix_frozen')


@torch.no_grad()
def validate_epoch(model, loader, device, name, digest):
    path = EVAL_DIR / name
    rank = dist.get_rank()
    if rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    model.eval()
    ids, selected, poses, ade = [], [], [], []
    for x, index, target in loader:
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        pred = model(x, return_details=True)
        assert torch.equal(pred['score'].argmax(dim=1), pred['selected'])
        ids.extend(index.tolist())
        selected.append(pred['selected'].cpu().numpy())
        output = pred['poses'].cpu()
        poses.append(output.numpy())
        ade.append((output[..., :2] - target[..., :2]).norm(dim=-1).mean(-1).numpy())
    verify_device_nodes()
    tokens = [loader.dataset.tokens[i] for i in ids]
    np.savez(
        path / f'rank_{rank}.npz',
        tokens=tokens, index=ids,
        selected=np.concatenate(selected),
        poses=np.concatenate(poses),
        ade=np.concatenate(ade),
    )
    dist.barrier()
    if rank == 0:
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_PORT', 'MASTER_ADDR'):
            cpu.pop(key, None)
        subprocess.run(
            [
                sys.executable, '-Bu', '-c',
                f'from pathlib import Path; from env.e2e.v4a_val import score; '
                f'score(Path({str(path)!r}))',
            ],
            check=True, env=cpu,
        )
        result = read(path / 'metrics.json')
        assert result['slices']['all']['n'] == 18179 and sha(path / 'scores.npz') == result['scores_sha256']
        result.update(checkpoint_sha256=digest)
        save(path / 'metrics.json', result)
    dist.barrier()
    return read(path / 'metrics.json')


def main():
    cfg = config('frozen')
    assert cfg['seed'] == 0 and cfg['epochs'] == 12 and not cfg['amp']
    assert cfg['per_device_batch_size'] == 8 and cfg['global_batch_size'] == 32
    assert cfg['backbone_mode'] == 'frozen' and cfg['backbone_lr'] == 0.0

    device, proof = setup()
    rank = device.index
    dist.init_process_group(backend='nccl', timeout=timedelta(hours=3))
    assert dist.get_backend() == 'nccl' and dist.get_world_size() == 4 and dist.get_rank() == rank
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic

    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=False)
        stream = (OUT / 'iterations.jsonl').open('x', buffering=1)
    dist.barrier()

    monitor = TrainingMonitor(OUT, device, rank, 4)
    data = V4ADataset(cfg, 'train')
    assert len(data) == 85109
    indices = epoch_indices(len(data), 0, rank)
    per_epoch = len(indices) // 8
    assert per_epoch == 2660
    loader = DataLoader(
        data, sampler=indices, batch_size=8,
        num_workers=cfg['workers'], pin_memory=True,
        prefetch_factor=cfg['prefetch_factor'], persistent_workers=True,
    )
    val = ValImages(cfg, 'val')
    assert len(val) == 18179
    val_loader = DataLoader(
        val, sampler=range(rank, len(val), 4), batch_size=8,
        num_workers=4, pin_memory=True, prefetch_factor=2,
    )

    torch.manual_seed(0)
    model = build(cfg).to(device)
    net = DistributedDataParallel(model, device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = optimizer(model, cfg)
    trainable = [p for g in opt.param_groups for p in g['params']]
    assert set(trainable) == {p for p in model.parameters() if p.requires_grad}

    step = 0
    stop_flag = torch.zeros(1, dtype=torch.int32, device=device)
    for epoch in range(1, cfg['epochs'] + 1):
        indices[:] = epoch_indices(len(data), epoch - 1, rank)
        net.train()
        assert not model.img_backbone.training
        torch.manual_seed(4 * (epoch - 1) + rank)
        dist.barrier()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for batch in loader:
            step += 1
            x, y = move(batch, device)
            pred, raw, weighted = training_forward(net, model, x, y, cfg)
            total = sum(weighted.values())
            stats = torch.stack([total.detach(), *[raw[k].detach() for k in KEYS]])
            dist.all_reduce(stats)
            stats /= 4
            monitor.check_finite(stats, step, epoch)
            total.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, cfg['grad_clip'])
            monitor.check_finite(grad, step, epoch, phase='gradient')
            factor = rate(step - 1, per_epoch * cfg['epochs'], cfg)
            opt.param_groups[0]['lr'] = cfg['lr'] * factor
            opt.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema, model, cfg['ema_decay'])
            if step <= 100 or step % 100 == 0:
                verify_device_nodes()
            torch.cuda.synchronize()
            dt = time.perf_counter() - tic
            if rank == 0:
                row = dict(
                    update=step, epoch=epoch, timestamp=time.time(), finite=True,
                    total=stats[0].item(), losses=dict(zip(KEYS, stats[1:].tolist())),
                    grad_preclip=grad.item(), lr=cfg['lr'] * factor, step_seconds=dt,
                )
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                if step == 1 or step % 20 == 0:
                    for k, v in dict(**row['losses'], total=row['total'], lr=row['lr'], grad=row['grad_preclip']).items():
                        monitor.writer.add_scalar('train/' + k, v, step)
                    print(json.dumps(row), flush=True)
                    monitor.writer.flush()
            del batch, pred, y, raw, weighted, total, x
            tic = time.perf_counter()

        for buf in ema.buffers():
            dist.broadcast(buf, 0)
        digest = None
        if rank == 0:
            path = OUT / f'epoch_{epoch}.ckpt'
            digest = atomic_checkpoint(
                path, model=model.state_dict(), ema=ema.state_dict(),
                optimizer=opt.state_dict(), config=cfg, epoch=epoch, step=step, ema_updates=step,
            )
            save(path.with_suffix('.json'), dict(epoch=epoch, step=step, sha256=digest))
        metrics = validate_epoch(ema, val_loader, device, f'epoch_{epoch}', digest)
        if rank == 0:
            curve_path = OUT / 'curve.json'
            curve = read(curve_path) if curve_path.exists() else []
            record = dict(epoch=epoch, step=step, **metrics)
            improved, drop_count = update_curve(curve, record)
            if improved:
                best_sha = atomic_checkpoint(
                    OUT / 'best.ckpt', ema=ema.state_dict(), config=cfg,
                    epoch=epoch, step=step, val_score=record['val_score'],
                )
                save(OUT / 'best.json', dict(**record, sha256=best_sha))
            save(curve_path, curve)
            for key, value in metrics['metrics'].items():
                monitor.writer.add_scalar('val/' + key, value, step)
            monitor.writer.flush()
            print('validated', json.dumps(curve[-1]), flush=True)
            if drop_count >= 2:
                print(f'Early stopping triggered at epoch {epoch} (drop_count={drop_count} >= 2)', flush=True)
                stop_flag.fill_(1)
        dist.broadcast(stop_flag, 0)
        if int(stop_flag.item()) == 1:
            break

    verify_device_nodes()
    monitor.close()
    if rank == 0:
        stream.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
