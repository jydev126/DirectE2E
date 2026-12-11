"""Single locked navtest inference, only after eight epochs and full-val EMA selection."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from env.e2e.listwise_cache import atomic_json, digest, read
from env.e2e.listwise_runtime import (alternate_native_score, load_config, load_generator,
                                     merge_indexed, setup_device, summarize_selection)
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.navsim_listwise_planner import NavsimListwisePlanner


class TestInputs(Dataset):
    def __init__(self, loader, table, ids):
        self.loader, self.table, self.ids = loader, table, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, position):
        import cv2
        from env.navsim.data import features
        cv2.setNumThreads(1)
        i = self.ids[position]
        token = str(self.table['tokens'][i])
        inputs = features(self.loader.get_agent_input_from_token(token))
        return i, inputs, torch.from_numpy(self.table['poses64'][i].copy())


def bootstrap_delta(values, logs, seed=0, repeats=5000):
    names, inverse = np.unique(logs, return_inverse=True)
    totals = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    selections = rng.integers(len(names), size=(repeats, len(names)))
    estimate = totals[selections].sum(-1) / counts[selections].sum(-1)
    return dict(mean=float(values.mean()), ci95=np.quantile(estimate, [.025, .975]).tolist(),
                logs=len(names), resamples=repeats, unit='log clusters, frame-weighted ratio')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/e2e/navsim_depth_listwise_scorer.json')
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--table', type=Path, default=Path('eval_results/e2e/navsim_depth_scorer/depth_all64.npz'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    finished, best = read(args.training / 'completed.json'), read(args.training / 'best.json')
    if finished['stage'] != 'train' or finished['updates'] != 8 * 2659 or not read(args.release)['passed']:
        raise ValueError('Eight epochs and Stage 2 release must precede navtest')
    checkpoint = args.training / 'best_ema.pth'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if ck['config'] != config or ck['epoch'] != best['epoch']:
        raise ValueError('Best full-val EMA checkpoint identity mismatch')
    vals = [read(args.training / f'val_epoch_{epoch}.json') for epoch in range(1, 9)]
    scores = [v['scorer']['means']['PDMS'] for v in vals]
    if best['epoch'] != int(np.argmax(scores)) + 1 or any(v['samples'] != 18179 for v in vals):
        raise ValueError('Checkpoint was not selected by all eight complete val EMA results')
    ident = read(Path(config['stage1_root']) / 'manifests_v3/val_manifest.json')['identity']
    if digest(args.table) != 'e99dc0ab930b17227a02b91fafe859d6ec28dfa285d56ad0e80051b52a9448dd':
        raise ValueError('Historical canonical navtest table drift')
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    device, proof = setup_device(config['seed'])
    if world != 4:
        raise ValueError('Four guarded ranks required')
    dist.init_process_group('nccl')
    args.out.mkdir(parents=True, exist_ok=True)
    frozen_record = dict(checkpoint_sha256=digest(checkpoint), best_epoch=best['epoch'],
        full_val_ema_PDMS=best['val_ema_PDMS'], table_sha256=digest(args.table),
        config_sha256=digest(args.config), source_sha256=digest(__file__),
        selection_rule='full-val EMA PDMS only, earliest epoch for exact ties')
    if rank == 0:
        lock = args.out / 'frozen_before_test.json'
        if lock.exists() and read(lock) != frozen_record:
            raise ValueError('Attempted to change frozen model after navtest started')
        atomic_json(lock, frozen_record)
    atomic_json(args.out / f'device_rank{rank}.json', proof)
    with np.load(args.table, allow_pickle=False) as source:
        table = {k: source[k] for k in source.files}
    tokens = table['tokens']
    import yaml
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import SceneLoader
    from env.navsim.data import sensor_config
    spec = yaml.safe_load((Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml').read_text())
    if len(tokens) != 12146 or len(set(tokens)) != 12146 or set(tokens) != set(spec['tokens']):
        raise ValueError('Incomplete or duplicated navtest tokens')
    spec.pop('_target_', None)
    spec.pop('_convert_', None)
    root = Path(os.environ['OPENSCENE_DATA_ROOT'])
    scene_loader = SceneLoader(root / 'navsim_logs/test', root / 'sensor_blobs/test', SceneFilter(**spec), sensor_config())
    if set(scene_loader.tokens) != set(tokens):
        raise ValueError('Input/table navtest mismatch')
    logs = np.asarray([scene_loader.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
    model = NavsimListwisePlanner(load_generator(ident, device)).to(device).eval()
    model.scorer.load_state_dict(ck['ema'], strict=True)
    loader = DataLoader(TestInputs(scene_loader, table, list(range(rank, len(tokens), world))),
        batch_size=8, num_workers=config['workers_per_rank'], pin_memory=True, prefetch_factor=2)
    saved, start = [], time.perf_counter()
    with torch.no_grad():
        for indices, features, poses in loader:
            x = {k: v.to(device, non_blocking=True) for k, v in features.items()}
            output = model(x, poses.to(device, non_blocking=True))
            if not all(torch.isfinite(output[k]).all() for k in ('z_sub', 'z_im', 'score')):
                raise ValueError('Nonfinite final logits')
            old = {k: torch.from_numpy(table[k][indices.numpy()]).to(device) for k in ('z_safe', 'z_im')}
            row = {k: output[k].cpu().numpy() for k in ('z_sub', 'z_im', 'score', 'selected')}
            row.update(indices=indices.numpy(), native_alternative=alternate_native_score(old).argmax(-1).cpu().numpy(),
                       ego_status=features['ego_status'].numpy())
            saved.append(row)
            if len(saved) % 100 == 0:
                print(dict(navtest_rank=rank, samples=sum(len(r['indices']) for r in saved)), flush=True)
    payload = {k: np.concatenate([r[k] for r in saved]) for k in saved[0]}
    np.savez(args.out / f'rank_{rank}.npz', **payload)
    atomic_json(args.out / f'rank_{rank}.json', dict(samples=len(payload['indices']), seconds=time.perf_counter() - start,
        actual_device_nodes=verify_device_nodes(), frozen=frozen_record))
    parts = [None] * world
    dist.all_gather_object(parts, payload)
    if rank == 0:
        merged = merge_indexed(parts, len(tokens))
        if not np.array_equal(merged['selected'], merged['score'].argmax(-1)):
            raise ValueError('Final choice differs from the shared S')
        np.savez(args.out / 'choices.npz', tokens=tokens, log_names=logs, **merged)
        metrics = table['metrics'].astype(np.float64)
        rr = np.arange(len(tokens))
        new = metrics[rr, merged['selected']]
        native = metrics[rr, table['selected']]
        oracle = metrics[..., 6].max(-1)
        results = dict(samples=len(tokens), frozen=frozen_record,
            scorer=summarize_selection(metrics, merged['selected']),
            native_original=summarize_selection(metrics, table['selected']),
            native_ddc0_imi003=summarize_selection(metrics, merged['native_alternative']),
            oracle=summarize_selection(metrics, metrics[..., 6].argmax(-1)),
            changed_frames=int((merged['selected'] != table['selected']).sum()),
            delta_vs_native=bootstrap_delta(new[:, 6] - native[:, 6], logs),
            oracle_gap_recovered=float((new[:, 6].mean() - native[:, 6].mean()) / (oracle.mean() - native[:, 6].mean())),
            canonical_trajectories_unchanged=True)
        speed = np.linalg.norm(merged['ego_status'][:, :2], axis=-1)
        yaw = np.abs(table['poses64'][rr, table['selected'], -1, 2])
        masks = dict(stationary=speed < .5, slow=(speed >= .5) & (speed < 5), medium=(speed >= 5) & (speed < 10),
                     fast=speed >= 10, straight=yaw < .2, turning=yaw >= .2)
        results['slices'] = {k: dict(samples=int(mask.sum()), scorer_PDMS=float(new[mask, 6].mean()),
            native_PDMS=float(native[mask, 6].mean())) for k, mask in masks.items() if mask.any()}
        results['slice_definition'] = 'ego speed m/s; turning uses native canonical final |yaw| >= .2 rad, independent of new selection'
        atomic_json(args.out / 'results.json', results)
        print(json.dumps(results), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
