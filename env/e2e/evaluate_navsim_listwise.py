"""Full-val canonical lookup; native controls and scorer EMA share exact labels."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from env.e2e.listwise_cache import atomic_json, digest
from env.e2e.listwise_runtime import (CanonicalDataset, alternate_native_score, load_config,
    load_generator, merge_indexed, setup_device, summarize_selection, to_device)
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.navsim_listwise_planner import NavsimListwisePlanner


@torch.no_grad()
def validate(model, dataset, config, device, native=False, batch_size=8):
    """Unpadded strided sampler: exactly one result per val token, including tail."""
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    distributed = dist.is_initialized()
    if distributed:
        dist.barrier()
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, sampler=range(rank, len(dataset), world),
        num_workers=config['workers_per_rank'], pin_memory=True, prefetch_factor=2)
    records = dict(indices=[], selected=[])
    if native:
        records.update(native_replay=[], native_alternative=[], native_safe_logits=[], native_im_logits=[])
    forward_seconds, lookup_seconds, native_seconds, batches = 0., 0., 0., 0
    start = time.perf_counter()
    for batch in loader:
        x, labels, indices = to_device(batch, device)
        torch.cuda.synchronize(device)
        begin = time.perf_counter()
        bev = model.frozen_bev(x)
        output = model.scorer(bev, labels['poses64'], x['ego_status'], x['command'])
        torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter() - begin
        begin = time.perf_counter()
        selected = output['selected'].cpu().numpy()
        # Exercise actual canonical lookup and reduction, not just record the argmax.
        chosen = dataset.arrays['metrics'][indices.numpy(), selected]
        if not np.isfinite(chosen).all():
            raise ValueError('Invalid official lookup')
        records['indices'].append(indices.numpy())
        records['selected'].append(selected)
        lookup_seconds += time.perf_counter() - begin
        if native:
            begin = time.perf_counter()
            online = model.generator.planner_head(bev, x['ego_status'], x['command'])
            records['native_replay'].append(online['selected'].cpu().numpy())
            records['native_alternative'].append(alternate_native_score(online).argmax(-1).cpu().numpy())
            records['native_safe_logits'].append(online['z_safe'].cpu().numpy())
            records['native_im_logits'].append(online['z_im'].cpu().numpy())
            torch.cuda.synchronize(device)
            native_seconds += time.perf_counter() - begin
        batches += 1
        if batches % 100 == 0:
            print(dict(validation_rank=rank, batches=batches, samples=sum(len(a) for a in records['indices'])), flush=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    payload = {k: np.concatenate(v) for k, v in records.items()}
    timing = dict(rank=rank, samples=len(payload['indices']), batches=batches, wall_seconds=elapsed,
                  forward_seconds=forward_seconds, lookup_seconds=lookup_seconds,
                  native_control_extra_seconds=native_seconds,
                  scorer_only_wall_seconds_estimate=elapsed-native_seconds,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device), actual_device_nodes=verify_device_nodes())
    parts, times = [payload], [timing]
    if distributed:
        parts, times = [None] * world, [None] * world
        dist.all_gather_object(parts, payload)
        dist.all_gather_object(times, timing)
    model.train(was_training)
    if rank != 0:
        return None, None
    merged = merge_indexed(parts, len(dataset))
    metrics = dataset.arrays['metrics']
    results = dict(samples=len(dataset), logs=len({r['log'] for r in dataset.records}),
        metric_names=['NC', 'DAC', 'EP', 'TTC', 'Comfort', 'DDC', 'PDMS'],
        scorer=summarize_selection(metrics, merged['selected']),
        native_original=summarize_selection(metrics, dataset.arrays['selected']),
        oracle=summarize_selection(metrics, metrics[..., 6].argmax(-1)), timing=times,
        full_val_wall_seconds=max(t['wall_seconds'] for t in times), canonical_lookup=True)
    results['full_val_scorer_only_seconds_estimate'] = max(t['scorer_only_wall_seconds_estimate'] for t in times)
    if native:
        results['native_ddc0_imi003'] = summarize_selection(metrics, merged['native_alternative'])
        results['native_replay_diagnostic'] = summarize_selection(metrics, merged['native_replay'])
        results['native_replay_changed'] = int((merged['native_replay'] != dataset.arrays['selected']).sum())
        results['native_alternative_formula'] = 'existing expected_pdms eps=1e-6, w_DDC=0, w_IMI=.03, w_corridor=.2'
    return results, merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/e2e/navsim_depth_listwise_scorer.json')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--native-baselines', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    device, _ = setup_device(config['seed'])
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        dist.init_process_group('nccl')
    ds = CanonicalDataset(config, 'val')
    model = NavsimListwisePlanner(load_generator(ds.manifest['identity'], device)).to(device)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ck['config'] != config:
        raise ValueError('Scorer checkpoint/config drift')
    model.scorer.load_state_dict(ck['ema'], strict=True)
    result, selections = validate(model, ds, config, device, args.native_baselines)
    if result is not None:
        result.update(checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint), weights='ema')
        atomic_json(args.out, result)
        np.savez(args.out.with_suffix('.npz'), tokens=np.asarray(ds.tokens), **selections)
        print(result, flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
