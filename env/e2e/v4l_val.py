"""Full 18,179-frame navtrain-val EMA evaluation for V4-L, reusing official v4a_val.score."""
import argparse
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

from env.e2e.v4l_runtime import build_model, load_config
import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, Subset

from env.e2e.v3_data import read, save, sha
from env.e2e.v4l_data import V4LDataset, v4l_features
from env.navsim import data


class ValImagesV4L(V4LDataset):
    def __getitem__(self, index):
        import cv2
        cv2.setNumThreads(1)
        token, history, target = self.record(index)
        assert token == self.tokens[index]
        agent = data.AgentInput.from_scene_dict_list(
            history, self.blobs, data.HISTORY, data.sensor_config(),
        )
        features = v4l_features(agent, self.front_hw, self.other_hw)
        return features, index, target


@torch.no_grad()
def validate_v4l(model, dataset, device, eval_dir, name, ckpt_sha='', amp_bf16=True, batch_size=4, workers=6):
    path = Path(eval_dir) / name
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    indices = list(range(rank, len(dataset), world_size))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )

    model.eval()
    raw = model.module if hasattr(model, 'module') else model
    ids, selected, poses, ade = [], [], [], []
    for x, index, target in loader:
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_bf16):
            bev = raw.encode_bev(x, return_depth=False)
        with torch.amp.autocast(device_type='cuda', enabled=False):
            pred = raw.planner_head(bev.float(), x['ego_status'].float(), x['command'].float())
        assert torch.equal(pred['score'].argmax(dim=1), pred['selected'])
        ids.extend(index.tolist())
        selected.append(pred['selected'].cpu().numpy())
        output = pred['poses'].cpu()
        poses.append(output.numpy())
        ade.append((output[..., :2] - target[..., :2]).norm(dim=-1).mean(-1).numpy())

    tokens = [dataset.tokens[i] for i in ids]
    np.savez(
        path / f'rank_{rank}.npz',
        tokens=tokens,
        index=ids,
        selected=np.concatenate(selected),
        poses=np.concatenate(poses),
        ade=np.concatenate(ade),
    )
    if dist.is_initialized():
        dist.barrier()

    if rank == 0:
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_PORT', 'MASTER_ADDR'):
            cpu.pop(key, None)
        subprocess.run(
            [
                sys.executable, '-Bu', '-c',
                f'from pathlib import Path; from env.e2e.v4a_val import score; '
                f'score(Path({str(path)!r}), world={world_size})',
            ],
            check=True,
            env=cpu,
        )
        result = read(path / 'metrics.json')
        assert result['slices']['all']['n'] == 18179 and sha(path / 'scores.npz') == result['scores_sha256']
        if ckpt_sha:
            result.update(checkpoint_sha256=ckpt_sha)
        save(path / 'metrics.json', result)
    if dist.is_initialized():
        dist.barrier()
    return read(path / 'metrics.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--config', default='configs/e2e/navsim_v4l.json')
    args = parser.parse_args()

    cfg = load_config(args.config)
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world_size > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))

    ckpt_path = Path(args.checkpoint)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = build_model(cfg, load_pretrained=False)
    model.load_state_dict(state['ema'], strict=True)
    model.to(device).eval()

    val_ds = ValImagesV4L(cfg, 'val')
    metrics = validate_v4l(
        model, val_ds, device, cfg['eval_dir'], args.name,
        ckpt_sha=sha(ckpt_path), amp_bf16=cfg.get('amp_bf16', True),
        batch_size=int(cfg['per_device_batch_size']), workers=int(cfg['workers']),
    )
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f'[V4-L val {args.name}] PDMS={metrics["slices"]["all"]["pdm_score"]:.6f}', flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
