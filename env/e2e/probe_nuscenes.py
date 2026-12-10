"""Frozen 1x1 BEV linear probe (514 params, 2 epochs, global BS=8) for DirectE2E nuScenes."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from env.e2e.nuscenes_data import NuScenesE2EDataset
from env.e2e.train_nuscenes import _move
from env.navsim.device_guard import initialize_guard
from env.runtime import digest
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner


class ProbeDataset(Dataset):
    def __init__(self, base_ds: NuScenesE2EDataset, target_dir: Path, split: str):
        self.base_ds = base_ds
        self.target_dir = target_dir
        self.split = split
        meta = json.loads((target_dir / f'{split}.json').read_text())
        assert meta['complete'] and meta['frames'] == len(base_ds)
        assert meta['tokens'] == base_ds.tokens
        self.hm = np.load(target_dir / f'{split}_has_map.npy')
        self.targets = None

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        if self.targets is None:
            self.targets = np.memmap(
                self.target_dir / f'{self.split}.dat',
                mode='r',
                dtype=np.uint8,
                shape=(len(self.base_ds), 2, 128, 128),
            )
        x, _ = self.base_ds[idx]
        t = torch.from_numpy(np.array(self.targets[idx], dtype=np.float32))
        v = torch.tensor([1.0, float(bool(self.hm[idx]))], dtype=torch.float32)
        return x, dict(target=t, valid=v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/e2e/nuscenes_base.json'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('work_dirs/e2e/nuscenes_cache'))
    p.add_argument('--targets', type=Path, default=Path('work_dirs/fb_mmp/probe_targets'))
    p.add_argument('--data-root', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    initialize_guard()
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    if world > 1:
        dist.init_process_group('nccl')

    cfg = json.loads(a.config.read_text())
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('tf32_cudnn', True))
    torch.set_num_threads(4)
    torch.manual_seed(0)

    train_base = NuScenesE2EDataset(a.data_root, a.cache, split='train', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    val_base = NuScenesE2EDataset(a.data_root, a.cache, split='val', history_frames=cfg['history_frames'], cameras=cfg['cameras'])
    train_ds = ProbeDataset(train_base, a.targets, 'train')
    val_ds = ProbeDataset(val_base, a.targets, 'val')

    per_dev = max(1, 8 // world)
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=False) if world > 1 else None
    train_loader = DataLoader(train_ds, sampler=train_sampler, batch_size=per_dev, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, sampler=range(rank, len(val_ds), world), batch_size=per_dev, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = NuScenesE2EPlanner(a.config, torch.from_numpy(np.load(a.cache / 'anchors_64_disp.npy')))
    model.load_state_dict(ckpt['ema'], strict=True)
    del ckpt
    model.to(device).eval().requires_grad_(False)
    versions = {k: v._version for k, v in model.state_dict(keep_vars=True).items()}

    probe_mod = torch.nn.Conv2d(256, 2, 1).to(device)
    probe = DDP(probe_mod, device_ids=[rank]) if world > 1 else probe_mod
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)

    for epoch in range(2):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for step, batch in enumerate(train_loader):
            x, y = _move(batch, device)
            with torch.no_grad():
                bev = model.encode_bev(x)
            logits = probe(bev)
            loss = (F.binary_cross_entropy_with_logits(logits, y['target'], reduction='none') * y['valid'][:, :, None, None]).sum() / (
                y['valid'].sum() * 128 * 128
            ).clamp_min(1.0)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if rank == 0 and step % 400 == 0:
                print(f'[probe_nuscenes] ep={epoch+1} step={step}/{len(train_loader)} loss={float(loss):.4f}', flush=True)

    yy, xx = torch.meshgrid(
        torch.arange(128, device=device, dtype=torch.float32) * 0.5 - 31.75,
        torch.arange(128, device=device, dtype=torch.float32) * 0.5 - 15.75,
        indexing='ij',
    )
    rr = torch.hypot(xx, yy)
    band_masks = [
        rr < 15.0,
        (rr >= 15.0) & (rr < 30.0),
        rr >= 30.0,
    ]
    stats = torch.zeros(11, device=device, dtype=torch.float64)
    probe.eval()
    with torch.no_grad():
        for batch in val_loader:
            x, y = _move(batch, device)
            pred = probe(model.encode_bev(x)) > 0
            tgt = y['target'] > 0.5
            vm = y['valid'] > 0.5
            for c in (0, 1):
                m = vm[:, c][:, None, None]
                stats[c * 2] += ((pred[:, c] & tgt[:, c]) & m).sum()
                stats[c * 2 + 1] += ((pred[:, c] | tgt[:, c]) & m).sum()
            for bi, bm in enumerate(band_masks):
                m = vm[:, 0][:, None, None] & bm[None]
                stats[4 + bi * 2] += ((pred[:, 0] & tgt[:, 0]) & m).sum()
                stats[4 + bi * 2 + 1] += ((pred[:, 0] | tgt[:, 0]) & m).sum()
            stats[10] += len(tgt)

    if world > 1:
        dist.all_reduce(stats)
    assert versions == {k: v._version for k, v in model.state_dict(keep_vars=True).items()}

    if rank == 0:
        v = stats.cpu().tolist()
        assert int(v[10]) == len(val_ds)
        res = dict(
            checkpoint=str(a.checkpoint),
            checkpoint_sha256=digest(a.checkpoint),
            vehicle_iou=v[0] / max(v[1], 1.0),
            drivable_iou=v[2] / max(v[3], 1.0),
            vehicle_iou_lt15m=v[4] / max(v[5], 1.0),
            vehicle_iou_15_30m=v[6] / max(v[7], 1.0),
            vehicle_iou_gt30m=v[8] / max(v[9], 1.0),
            train_epochs=2,
            train_samples_per_epoch=len(train_ds),
            val_samples=int(v[10]),
            trainable_parameters=514,
            model_frozen=True,
        )
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'linear_probe.json').write_text(json.dumps(res, indent=2) + '\n')
        print(json.dumps(res, indent=2), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
