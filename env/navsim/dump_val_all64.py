"""Guarded 4-PPU single-pass frozen inference on navtrain-val for multiple checkpoints."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import time
import zlib

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from env.navsim.v2a_data import NavtrainV2ADataset
from mmdet3d.models.fbbev.planner_head.navsim_losses import quality_targets
from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A


def _extract_val_log_names(index_path, expected_tokens):
    uri = Path(index_path).resolve().as_uri() + '?mode=ro&immutable=1'
    log_names = []
    tokens = []
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        for tok, blob in db.execute("SELECT token, data FROM scenes WHERE split='val' ORDER BY rowid"):
            history, _ = pickle.loads(zlib.decompress(blob))
            cam_path = str(next(iter(history[0]['cams'].values()))['data_path'])
            log_names.append(cam_path.split('/')[0])
            tokens.append(tok)
    if tokens[: len(expected_tokens)] != list(expected_tokens):
        raise ValueError('Token order mismatch between sqlite val split and NavtrainV2ADataset')
    return log_names[: len(expected_tokens)]


def _parse_checkpoints(spec):
    items = []
    for entry in spec.split(','):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(':')
        if len(parts) != 3:
            raise ValueError(f'Expected name:path:weights, got {entry!r}')
        name, path, wkey = parts
        if wkey not in ('ema', 'model'):
            raise ValueError(f'Expected weights in (ema, model), got {wkey!r}')
        items.append((name, Path(path), wkey))
    if not items:
        raise ValueError('No checkpoints specified')
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--checkpoints', type=str, required=True, help='Comma-separated name:path:weights')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0, help='Optional sample cap for smoke gate')
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))
    local = int(os.getenv('LOCAL_RANK', '0'))
    if world == 4 and os.getenv('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise ValueError('Formal 4-PPU runs must select physical PPU 4,5,6,7')

    from env.navsim.device_guard import initialize_guard
    device_proof = initialize_guard()
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')

    cfg = json.loads(args.config.read_text())
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))

    ds = NavtrainV2ADataset(args.index, os.environ['OPENSCENE_DATA_ROOT'], 'val', args.cache, include_aux=False)
    total_n = min(args.limit, len(ds)) if args.limit > 0 else len(ds)
    indices = list(range(rank, total_n, world))

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    if args.workers > 0:
        loader_kw['prefetch_factor'] = 2
    loader = DataLoader(ds, sampler=indices, **loader_kw)

    ckpt_specs = _parse_checkpoints(args.checkpoints)
    anchors = torch.from_numpy(np.load(args.cache / 'navtrain_anchors_64_disp.npy'))
    models = {}
    for name, cpath, wkey in ckpt_specs:
        ckpt = torch.load(cpath, map_location='cpu', weights_only=True)
        state = {k: v for k, v in ckpt[wkey].items() if not k.startswith('aux_heads.')}
        nq = int(state['planner_head.safe.1.2.bias'].shape[0])
        model = NavsimPlannerV2A(
            str(args.config),
            anchors,
            auxiliary=False,
            scoring_mode=cfg.get('scoring_mode', 'expected_pdms'),
            num_quality=nq,
        )
        model.load_state_dict(state, strict=True)
        models[name] = model.to(device).eval()

    bufs = {
        name: dict(
            idx=[], z_safe=[], z_im=[], layer_2_disp=[], layer_2_traj=[],
            layer_1_traj=[], gt_quality=[], gt_mask=[], proxy_pdms=[], ego_status=[],
        )
        for name, _, _ in ckpt_specs
    }

    offset = 0
    with torch.inference_mode():
        for b_i, (x_cpu, y_cpu) in enumerate(loader):
            bsz = x_cpu['images'].shape[0]
            batch_ids = indices[offset : offset + bsz]
            offset += bsz
            x = {k: v.to(device, non_blocking=True) for k, v in x_cpu.items()}
            y = {k: v.to(device, non_blocking=True) for k, v in y_cpu.items()}
            for name, model in models.items():
                out = model(x, return_details=True)
                final = out['layers'][-1]['traj']
                vec = out['layers'][-1]['heading']
                path_heading = torch.atan2(vec[..., 0], vec[..., 1])
                targets, mask = quality_targets(
                    final, y['target'], y, x['ego_status'], path_heading, include_ddc=(out['z_safe'].shape[-1] >= 6)
                )
                proxy = targets[..., 0] * targets[..., 1] * (
                    5.0 * targets[..., 3] + 5.0 * targets[..., 2] + 2.0 * targets[..., 4]
                ) / 12.0
                b = bufs[name]
                b['idx'].append(np.asarray(batch_ids, dtype=np.int32))
                b['z_safe'].append(out['z_safe'].cpu().numpy().astype(np.float32))
                b['z_im'].append(out['z_im'].cpu().numpy().astype(np.float32))
                b['layer_2_disp'].append(out['layers'][-1]['disp'].cpu().numpy().astype(np.float32))
                b['layer_2_traj'].append(final.cpu().numpy().astype(np.float32))
                b['layer_1_traj'].append(out['layers'][-2]['traj'].cpu().numpy().astype(np.float32))
                b['gt_quality'].append(targets.cpu().numpy().astype(np.float32))
                b['gt_mask'].append(mask.cpu().numpy().astype(np.float32))
                b['proxy_pdms'].append(proxy.cpu().numpy().astype(np.float32))
                b['ego_status'].append(x['ego_status'].cpu().numpy().astype(np.float32))
            if rank == 0 and ((b_i + 1) % 250 == 0 or offset >= len(indices)):
                print(
                    f'[val_dump rank0] {offset}/{len(indices)} ({time.perf_counter() - t0:.1f}s) '
                    f'peak_mib={torch.cuda.max_memory_allocated(device)/(1024**2):.1f}',
                    flush=True,
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, _, _ in ckpt_specs:
        b = bufs[name]
        shard = {k: np.concatenate(v, axis=0) for k, v in b.items()}
        np.savez(args.out_dir / f'_shard_{name}_r{rank}.npz', **shard)

    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    if world > 1:
        dist.barrier()

    if rank == 0:
        tokens = np.array(ds.tokens[:total_n])
        log_names = np.array(_extract_val_log_names(args.index, tokens))
        summary = dict(
            samples=int(total_n),
            checkpoints=[name for name, _, _ in ckpt_specs],
            rank0_peak_allocated_mib=peak_mib,
            seconds=time.perf_counter() - t0,
            device_proof=device_proof,
        )
        for name, _, _ in ckpt_specs:
            parts = [np.load(args.out_dir / f'_shard_{name}_r{r}.npz') for r in range(world)]
            merged = {}
            idx_all = np.concatenate([pt['idx'] for pt in parts], axis=0)
            order = np.argsort(idx_all)
            if not np.array_equal(idx_all[order], np.arange(total_n, dtype=np.int32)):
                raise RuntimeError(f'Shard index mismatch for {name}')
            for k in parts[0].files:
                if k == 'idx':
                    continue
                merged[k] = np.concatenate([pt[k] for pt in parts], axis=0)[order]
            merged['tokens'] = tokens
            merged['log_names'] = log_names
            np.savez(args.out_dir / f'val_all64_{name}.npz', **merged)
            for r in range(world):
                (args.out_dir / f'_shard_{name}_r{r}.npz').unlink()
        (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
