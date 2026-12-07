"""Fixed MMP 2-step / 100-step / full training using the same DDP implementation."""
import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from mmcv.parallel import scatter
from mmdet3d.datasets import build_dataset, build_dataloader
from env.tests.mmp_gates import config, initialized_model, save, ROOT


def average(tensor, world):
    if world > 1:
        dist.all_reduce(tensor)
        tensor.div_(world)
    return tensor


def gradient_ratio(depth, plan, model, world):
    selected = [(name, p) for name, p in model.named_parameters()
                if p.requires_grad and name.startswith(('img_backbone.', 'img_neck.'))]
    groups = {}
    for label, loss in [('depth', depth), ('plan', plan)]:
        gradients = torch.autograd.grad(loss, [p for _, p in selected], retain_graph=True, allow_unused=True)
        sums = {'img_backbone': loss.new_zeros(()), 'img_neck': loss.new_zeros(())}
        for (name, p), grad in zip(selected, gradients):
            value = torch.zeros_like(p) if grad is None else grad.detach().clone()
            average(value, world)
            sums[name.split('.')[0]] += value.float().square().sum()
        groups[label] = {name: float(v.sqrt()) for name, v in sums.items()}
        groups[label]['shared'] = math.sqrt(sum(v*v for v in groups[label].values()))
    return {name: dict(depth=groups['depth'][name], plan=groups['plan'][name],
                       R=groups['depth'][name]/max(groups['plan'][name], 1e-30))
            for name in ['img_backbone', 'img_neck', 'shared']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['gate4', 'gate5', 'fixcheck', 'train'])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rank, world, local = [int(os.environ.get(name, default)) for name, default in
                           [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')]]
    assert (a.stage in ['gate4', 'fixcheck'] and world == 1) or (a.stage not in ['gate4', 'fixcheck'] and world == 4)
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group('nccl')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    cfg = config()
    cfg.data.samples_per_gpu = 8
    if a.stage == 'train':
        for gate in range(1, 6):
            assert json.loads((ROOT/f'work_dirs/fb_mmp/gates/gate{gate}.json').read_text())['passed']
        calibration = json.loads((ROOT/'work_dirs/fb_mmp/gates/gate5.json').read_text())
        assert cfg.model.depth_net.loss_depth_weight == calibration['locked_w_depth']
    ds = build_dataset(cfg.data.train)
    dl = build_dataloader(ds, samples_per_gpu=8, workers_per_gpu=cfg.data.workers_per_gpu,
                          dist=world > 1, seed=0, runner_type='IterBasedRunner')
    model = initialized_model(cfg)
    if world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.train()
    # ResNet norm_eval is enforced by its train override; BN parameters remain frozen.
    backbone, other = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (backbone if name.startswith('img_backbone.') else other).append(param)
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=1e-5, initial_lr=1e-5),
                                   dict(params=other, lr=1e-4, initial_lr=1e-4)], weight_decay=.01)
    ema = deepcopy(model).eval()
    ema.requires_grad_(False)
    network = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model
    torch.manual_seed(rank)  # seed=0 with independent rank streams for command dropout
    steps = {'gate4': 2, 'fixcheck': 2, 'gate5': 100, 'train': 10548}[a.stage]
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out/f'rank{rank}.jsonl'
    if dest.exists():
        raise FileExistsError(dest)
    if rank == 0:
        cfg.dump(str(a.out/'resolved_config.py'))
        from env.runtime import digest
        sources = [Path(__file__), ROOT/'configs/bev_next/bev_planner_fb_mmp.py',
                   ROOT/'mmdet3d/datasets/pipelines/mmp_loading.py',
                   ROOT/'mmdet3d/models/fbbev/detectors/bev_planner_fb_mmp.py',
                   ROOT/'mmdet3d/models/fbbev/planner_head/drive_jepa_planner.py',
                   ROOT/'mmdet3d/models/fbbev/planner_head/mmp_geometry.py',
                   ROOT/'mmdet3d/models/fbbev/view_transformation/fb_mmp_projection.py']
        provenance = dict(stage=a.stage, seed=0, precision='FP32/TF32', world_size=world,
                          backbone_entries=318, source_sha256={str(f.relative_to(ROOT)):digest(f) for f in sources},
                          cache_manifest_sha256=digest(ROOT/'work_dirs/fb_mmp/cache/manifest.json'),
                          initializer_sha256=digest(cfg.model.img_backbone.init_cfg.checkpoint))
        snapshot = a.out.parent/'provenance'/'snapshot.json'
        if snapshot.exists():
            provenance['snapshot'] = json.loads(snapshot.read_text())
        if a.stage == 'train':
            assert snapshot.exists(), 'Record commit and source snapshot before training'
            assert cfg.model.depth_net.loss_depth_weight == .5
        (a.out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    torch.cuda.reset_peak_memory_stats()
    history, rows = deque(maxlen=200), []
    iterator = iter(dl)
    with dest.open('w', buffering=1) as log:
        for step in range(1, steps+1):
            begin = time.monotonic()
            data = scatter(next(iterator), [local])[0]
            data_time = time.monotonic()-begin
            multiplier = .001+.999*(1+math.cos(math.pi*(step-1)/10548))/2
            if step <= 500:
                multiplier *= 1-(1-(step-1)/500)*(1-1/3)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr']*multiplier
            optimizer.zero_grad(set_to_none=True)
            probe = a.stage == 'gate4' or (a.stage == 'gate5' and step == 100)
            # Probe iterations explicitly average autograd.grad and .grad across ranks;
            # no_sync avoids marking reducer parameters ready twice.
            context = network.no_sync() if world > 1 and probe else nullcontext()
            with context:
                losses = network(return_loss=True, **data)
                depth = losses['loss_depth']
                plan = sum(v for k, v in losses.items() if k.startswith('loss_') and k != 'loss_depth')
                total = depth+plan
                assert torch.isfinite(total), f'Nonfinite loss at {step}'
                norms = gradient_ratio(depth, plan, model, world) if probe else None
                total.backward()
            if world > 1 and probe:
                for param in model.parameters():
                    if param.grad is not None:
                        average(param.grad, world)
            missing = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
            assert not missing, f'Missing gradients: {missing}'
            # A finite global L2 norm certifies every gradient element; one reduction
            # avoids a device synchronization for each parameter tensor.
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                decay = .9990*(1-math.exp(-(10560+step)/2000))
                state = model.state_dict()
                for name, target in ema.state_dict().items():
                    if target.dtype.is_floating_point:
                        target.mul_(decay).add_(state[name].detach(), alpha=1-decay)
            metrics = {key: float(average(value.detach().clone(), world)) for key, value in losses.items()}
            torch.cuda.synchronize()
            timing = torch.tensor([time.monotonic()-begin, data_time], device=local)
            if world > 1:
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            row = dict(step=step, **metrics, grad_norm=float(grad_norm), step_seconds=float(timing[0]),
                       data_seconds=float(timing[1]), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, gradient_ratio=norms)
            log.write(json.dumps(row, allow_nan=False)+'\n'); rows.append(row); history.append(row)
            if rank == 0 and (step <= 2 or step % 10 == 0):
                print(json.dumps(row, allow_nan=False), flush=True)
            if a.stage == 'train' and step >= 3516 and len(history) == 200:
                window = list(history)
                previous = np.mean([x['loss_coll'] for x in window[:100]])
                current = np.mean([x['loss_coll'] for x in window[100:]])
                progress = sum(x['pred_distance'] for x in window[100:])/max(sum(x['gt_distance'] for x in window[100:]), 1e-9)
                assert not (current < previous and progress < .6), f'Hard stop: distance ratio={progress}, collision={current} < {previous}'
            if rank == 0 and a.stage == 'train' and step % 879 == 0:
                torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), iter=step,
                                meta=dict(iter=step, seed=0)), a.out/f'iter_{step}.pth')
                torch.save(dict(state_dict=ema.state_dict(), iter=step, updates=10560+step), a.out/f'iter_{step}_ema.pth')
    if world > 1:
        dist.barrier()
    if rank == 0 and a.stage != 'train':
        result = dict(passed=True, updates=steps, world_size=world, samples_per_gpu=8,
                      gradient_ratio=rows[-1]['gradient_ratio'], all_gradients_finite=True,
                      peak_allocated_mib=max(r['peak_allocated_mib'] for r in rows),
                      peak_reserved_mib=max(r['peak_reserved_mib'] for r in rows),
                      logs=str(a.out), initial_w_depth=cfg.model.depth_net.loss_depth_weight)
        rank_peaks = {}
        for worker in range(world):
            worker_rows = [json.loads(line) for line in (a.out/f'rank{worker}.jsonl').read_text().splitlines()]
            assert len(worker_rows) == steps
            rank_peaks[str(worker)] = dict(allocated_mib=max(x['peak_allocated_mib'] for x in worker_rows),
                                            reserved_mib=max(x['peak_reserved_mib'] for x in worker_rows))
        result['rank_peaks'] = rank_peaks
        result['peak_allocated_mib'] = max(x['allocated_mib'] for x in rank_peaks.values())
        result['peak_reserved_mib'] = max(x['reserved_mib'] for x in rank_peaks.values())
        if a.stage == 'gate5':
            r = rows[-1]['gradient_ratio']['shared']['R']
            locked = .2 if .5 <= r <= 3 else .1 if r > 3 else .5
            result.update(locked_w_depth=locked, calibration_count=1,
                          steady_step_seconds_mean=float(np.mean([x['step_seconds'] for x in rows[10:99]])),
                          steady_step_seconds_median=float(np.median([x['step_seconds'] for x in rows[10:99]])),
                          first10_losses={k:float(np.mean([x[k] for x in rows[:10]])) for k in rows[0] if k.startswith('loss_')},
                          last10_losses={k:float(np.mean([x[k] for x in rows[-10:]])) for k in rows[0] if k.startswith('loss_')})
        elif a.stage == 'gate4':
            result['batch_ratios'] = [r['gradient_ratio'] for r in rows]
        if a.stage == 'fixcheck':
            (a.out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        else:
            save(a.stage, result)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
