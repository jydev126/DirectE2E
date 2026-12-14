"""100-step DDP check and fresh training with current-frame token inputs."""
import argparse
import copy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, Dataset

from env.e2e.build_ego3d_cache import cache_identity, frame_path, load_frame, sample_indices
from env.e2e.v3_data import read, save, manifest, sha
from env.e2e.v5a_common import audit, planner_type, setup
from env.e2e.v4_data import V4Dataset
from env.navsim.device_guard import verify_device_nodes
from env.navsim.training_monitor import TrainingMonitor


class PackedDataset(Dataset):
    def __init__(self, cfg, split, sample=False):
        self.root = Path(cfg['work_dir']) / 'cache'
        self.split = split
        self.dataset = V4Dataset(read(cfg['v4_config']), split)
        rows = manifest(cfg['manifests'], split)
        indices = sample_indices(len(rows)) if sample else list(range(len(rows)))
        stage = 'sample' if sample else 'full'
        info = read(self.root / f'{stage}_{split}.json')
        self.records = info['records']
        if info['binding'] != sha(self.root/'identity.json') or len(self.records) != len(indices):
            raise ValueError('Incomplete cache')
        for i, r in zip(indices, self.records):
            if r['index'] != i or r['token'] != rows[i]['token']:
                raise ValueError('Token order mismatch')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        token, history, target = self.dataset.record(r['index'])
        if token != r['token']:
            raise ValueError('Index join failed')
        frame = history[-1]
        x = load_frame(frame_path(self.root, self.split, token), r['sha256'])
        x.update(ego_status=np.array(frame['ego_dynamic_state'], np.float32),
                 command=np.array(frame['driving_command'], np.float32))
        if self.split == 'val':
            return x, idx
        return x, self.dataset.labels(r['index'], torch.from_numpy(target))


def objectives(pred, labels, ego, weights):
    from directe2e_heads.navsim_v4_planner_head import generation_losses, scorer_loss
    from directe2e_heads.v3_sampling import DeterministicSampling
    with DeterministicSampling():
        losses = generation_losses(pred, labels)
        losses['scorer'] = scorer_loss(pred, labels, ego)
    return {k: val*weights[k] for k, val in losses.items()}


def branches(model):
    visual, planner = [], []
    for name, param in model.named_parameters():
        is_visual = name.startswith('vis_proj.') or '.cross.' in name
        (visual if is_visual else planner).append(param)
    return visual, planner


def release(config):
    cfg = read(config)
    work = Path(cfg['work_dir'])
    spec = cache_identity(cfg)
    binding = read(work/'cache/identity.json')
    if any(binding[k] != v for k, v in spec.items()):
        raise ValueError('Teacher or dataset drift')
    root = Path('mmdet3d/models/fbbev/planner_head')
    files = [Path(cfg['v4_config']), Path(read(cfg['v4_config'])['cache'])/'sample_weight.npy',
             Path(config), Path(__file__), Path('env/e2e/v5a_common.py'), root/'kinematic_bicycle.py',
             root/'ego3d_rope_v5_head.py', work/'cache/identity.json', work/'cache/sample_train.json']
    v4 = read(cfg['v4_config'])
    files += [root/name for name in ('navsim_v4_planner_head.py', 'navsim_v3_planner_head.py',
              'navsim_mmp_head.py', 'physical_potential_losses.py', 'navsim_losses.py',
              'v3_sampling.py', 'mmp_geometry.py', 'navsim_listwise_scorer.py')]
    files += [Path('env/e2e/v4_data.py'), Path(v4['road_cache'])/'manifest.json',
              Path(v4['cache'])/'identity.json']
    return {str(f.resolve().relative_to(Path.cwd())): sha(f) for f in files}


def require_gate(config):
    gate = Path(read(config)['work_dir']) / 'gate'
    result = read(gate/'summary.json')
    if (not result['passed'] or result['release'] != release(config)
            or result['steps'] != 100 or not all(result['checks'].values())
            or result['log_sha256'] != sha(gate/'iterations.jsonl')):
        raise RuntimeError('No matching passed 100-update gate')


def build(cfg, ckpt):
    if sha(ckpt) != cfg['v4_ema_sha256']:
        raise ValueError('V4 EMA checkpoint mismatch')
    # Only materialize surviving planner keys from the memory-mapped archive.
    state = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    if state['epoch'] != 8 or state['config'] != read(cfg['v4_config']):
        raise ValueError('Unexpected source configuration or epoch')
    model = planner_type()(state['config']['energy'])
    model.load_planner(state['ema'])
    return model


def check_outputs(pred):
    tensors = [v for v in pred.values() if torch.is_tensor(v)]
    tensors.extend(v for layer in pred['layers'] for v in layer.values())
    return torch.stack([torch.isfinite(v.detach()).all() for v in tensors]).all()


@torch.no_grad()
def blind_probe(model, x):
    model.eval()
    normal = model(**x)
    blind = model(**dict(x, valid_mask=torch.zeros_like(x['valid_mask'])))
    if not (check_outputs(normal) and check_outputs(blind)):
        raise FloatingPointError('Nonfinite paired outputs')
    return dict(poses=float((normal['poses'][..., :2]-blind['poses'][..., :2]).norm(dim=-1).max()),
                score=float((normal['score']-blind['score']).abs().max()),
                candidates=float((normal['candidates'][..., :2]-blind['candidates'][..., :2]).norm(dim=-1).max()))


def gate_decision(rows, peers):
    ratios = [r['ratio'] for r in rows if 20 <= r['step'] <= 100]
    checks = dict(architecture=len(peers) == 4 and all(p['modules_checked'] for p in peers),
                  gradients=len(ratios) == 81 and all(.05 <= r <= 5. for r in ratios),
                  blind=all(max(p['blind']['poses'], p['blind']['score']) > 1e-5 for p in peers),
                  finite=len(rows) == 100 and all(r['finite'] for r in rows),
                  memory=all(p['peak_gib'] < 27. for p in peers),
                  devices=[p['physical'] for p in peers] == [4, 5, 6, 7])
    return dict(checks=checks, passed=all(checks.values()), steps=len(rows), devices=peers,
                ratio_min=min(ratios), ratio_median=float(np.median(ratios)), ratio_max=max(ratios),
                bad_steps=[r['step'] for r in rows if r['step'] >= 20 and not .05 <= r['ratio'] <= 5.])


def order_for(n, rank, epoch, batch, gate):
    size = 4*batch
    count = 100*size if gate else math.ceil(n/size)*size
    rng = np.random.default_rng(epoch)
    indices = np.concatenate([rng.permutation(n) for _ in range(math.ceil(count/n))])
    return indices[:count][rank::4].tolist()


def norm(branch):
    grads = [p.grad for p in branch if p.requires_grad]
    if any(g is None for g in grads):
        raise RuntimeError('Disconnected parameters')
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads]))


def move(x, device):
    return {k: v.to(device, non_blocking=True) for k, v in x.items()}


def train(config, ckpt, stage):
    cfg = read(config)
    probe = stage == 'gate'
    if not probe:
        require_gate(config)
    out = Path(cfg['work_dir']) / stage
    out.mkdir(exist_ok=True, parents=True)
    device, proof = setup()
    rank = device.index
    if int(os.environ['WORLD_SIZE']) != 4:
        raise ValueError('Expected four ranks')
    dist.init_process_group('nccl', timeout=timedelta(hours=2))
    if rank == 0:
        provenance = release(config)
        stream = (out/'iterations.jsonl').open('x', buffering=1)
    dist.barrier()
    monitor = TrainingMonitor(out, device, rank, 4)
    net = build(cfg, ckpt).to(device)
    names = audit(net)
    if rank == 0:
        save(out/'modules.json', names)
        save(out/'release.json', provenance)
    proof['modules_checked'] = len(names)
    save(out/f'rank_{rank}.json', proof)
    visual, planner = branches(net)
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    v4 = read(cfg['v4_config'])
    batch = cfg['per_device_batch_size']
    data = PackedDataset(cfg, 'train', probe)
    indices = order_for(len(data), rank, 0, batch, probe)
    loader = DataLoader(data, batch_size=batch, sampler=indices, num_workers=cfg['workers'],
                        persistent_workers=True, pin_memory=True)
    if not probe:
        from env.e2e.v5a_val import validate
        val = PackedDataset(cfg, 'val')
        val_loader = DataLoader(val, batch_size=batch, sampler=range(rank, len(val), 4),
                                num_workers=cfg['workers'], persistent_workers=True)
    total = cfg['epochs'] * math.ceil(85109/(4*batch))
    warm = cfg['warmup_steps']
    rows = []
    step = 0
    for epoch in range(1, 2 if probe else cfg['epochs']+1):
        indices[:] = order_for(len(data), rank, epoch-1, batch, probe)
        torch.manual_seed(4*(epoch-1) + rank)
        ddp.train()
        start = time.monotonic()
        for x, y in loader:
            x, y = move(x, device), move(y, device)
            step += 1
            factor = step/warm if step <= warm else .001+.999*.5*(1.+math.cos(math.pi*(step-warm)/(total-warm)))
            opt.param_groups[0]['lr'] = lr = cfg['lr']*factor
            opt.zero_grad(set_to_none=True)
            pred = ddp(**x)
            losses = objectives(pred, y, x['ego_status'], v4['loss_weights'])
            loss = sum(losses.values())
            numbers = torch.stack([loss.detach(), *[v.detach() for v in losses.values()]])
            dist.all_reduce(numbers)
            numbers /= 4
            monitor.check_finite(numbers, step, epoch)
            loss.backward()
            vis, plan = norm(visual), norm(planner)
            projection = norm(net.vis_proj.parameters())
            attention = norm([p for n, p in net.named_parameters() if '.cross.' in n])
            ratio = vis / plan
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['grad_clip'])
            monitor.check_finite(torch.stack([grad, vis, plan, ratio]), step, epoch, 'gradients')
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.-v4['ema_decay'])
            valid = check_outputs(pred) & (projection > 0) & (attention > 0)
            if probe:
                valid = valid & torch.stack([torch.isfinite(p.detach()).all() for p in net.parameters()]).all()
            peak = torch.cuda.max_memory_allocated() / 2**30
            check = torch.tensor([float(valid), float(peak < 27.)], device=device)
            dist.all_reduce(check, op=dist.ReduceOp.MIN)
            if not check.all():
                monitor.stop('nonfinite_output_or_memory_limit', step, epoch, is_finite=bool(check[0]))
            if rank == 0:
                fields = dict(zip(['total', *losses.keys()], numbers.tolist()))
                fields.update(lr=lr, vis_grad=float(vis), planner_grad=float(plan), ratio=float(ratio),
                              projection_grad=float(projection), attention_grad=float(attention),
                              grad_preclip=float(grad), peak_gib=peak)
                row = dict(step=step, epoch=epoch, finite=True, seconds=time.monotonic()-start, **fields)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                for k, value in fields.items():
                    monitor.writer.add_scalar('train/'+k, value, step)
                if probe:
                    rows.append(row)
                if step <= 2 or step % 20 == 0:
                    print(json.dumps(row), flush=True)
                    monitor.writer.flush()
            del pred, losses, loss
        if probe:
            if step != 100:
                raise RuntimeError('Incomplete gate')
            proof['blind'] = blind_probe(net, x)
            proof.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, nodes=verify_device_nodes())
            save(out/f'rank_{rank}.json', proof)
            dist.barrier()
            if rank == 0:
                stream.close()
                summary = gate_decision(rows, [read(out/f'rank_{i}.json') for i in range(4)])
                summary.update(release=provenance, log_sha256=sha(out/'iterations.jsonl'))
                save(out/'summary.json', summary)
                for k, value in proof['blind'].items():
                    monitor.writer.add_scalar('blind/'+k, value, step)
                print(json.dumps(summary), flush=True)
            dist.barrier()
            break
        if validate(ema, val_loader, device, cfg, out, epoch, step, monitor.writer):
            break
    monitor.close()
    if rank == 0 and not probe:
        stream.close()
    dist.destroy_process_group()
    if probe and not read(out/'summary.json')['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--stage', choices=('gate', 'train'), required=True)
    a = p.parse_args()
    train(a.config, a.ckpt, a.stage)
