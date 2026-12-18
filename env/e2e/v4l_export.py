"""V4-L EMA inference export for navtest (12,146 frames) and navhard (smoke 32 / full 5,912)."""
import argparse
import os
from datetime import timedelta
from pathlib import Path
import sys

from env.e2e.v4l_runtime import build_model, load_config
import cv2
import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, Subset

from env.e2e.listwise_cache import digest, read
from env.e2e.v4b_stage2 import metadata, write_arrays
from env.e2e.v4l_data import v4l_features


class V4LSceneDataset:
    def __init__(self, scenes, tokens, front_hw, other_hw):
        self.scenes = scenes
        self.tokens = tokens
        self.front_hw = front_hw
        self.other_hw = other_hw

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        agent = self.scenes.get_agent_input_from_token(str(self.tokens[i]))
        return i, v4l_features(agent, self.front_hw, self.other_hw)


def _load_hard_tokens(mode, eval_root):
    hard_dir = Path('eval_results/e2e/navsim_navhard_two_stage').resolve()
    sys.path.insert(0, str(hard_dir))
    import protocol as p
    plan = p.read_plan()
    tokens = p.flatten(plan['smoke'])
    if mode == 'full':
        smoke = read(Path(eval_root) / 'navhard/smoke/passed.json')
        assert smoke['passed'] and smoke['valid'] == 32 and smoke['binding'] == plan['binding']
        first = set(tokens)
        tokens += [t for t in p.flatten(plan['groups']) if t not in first]
    assert len(tokens) == len(set(tokens)) == (32 if mode == 'smoke' else 5912)
    return p, plan, np.array(tokens)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['navtest', 'smoke', 'full'], required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', default='configs/e2e/navsim_v4l.json')
    args = parser.parse_args()

    cfg = load_config(args.config)
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world_size > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))

    ckpt_path = Path(args.checkpoint)
    from env.e2e.v4b_runtime import setup_5090
    setup_5090(cfg['deterministic'], cfg['tf32_matmul'], cfg['seed'])
    train = Path(cfg['work_dir']) / 'train'
    assert world_size == 8 and ckpt_path == train / 'best.pth'
    curve = read(train / 'curve.json')
    assert [m['epoch'] for m in curve] == cfg['val_epochs']
    best = max(curve, key=lambda m: m['pdms'])
    ckpt_sha = digest(ckpt_path)
    assert best == read(train / 'best.json') and ckpt_sha == best['checkpoint_sha256']
    metrics = read(Path(cfg['eval_dir']) / f"epoch_{best['epoch']}" / 'metrics.json')
    assert metrics['checkpoint_sha256'] == ckpt_sha and metrics['val_score'] == best['pdms']
    assert metrics['slices']['all']['n'] == 18179
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = build_model(cfg, load_pretrained=False)
    model.load_state_dict(state['ema'], strict=True)
    model.to(device).eval().requires_grad_(False)

    front_hw = tuple(cfg['v4l']['front_hw'])
    other_hw = tuple(cfg['v4l']['other_hw'])
    eval_root = Path(cfg['eval_dir'])

    if args.mode == 'navtest':
        from env.navsim import data as nav_data
        from navsim.common.dataloader import SceneLoader
        from navsim.common.dataclasses import SceneFilter
        tokens, logs, _, spec = metadata()
        data = Path(os.environ['OPENSCENE_DATA_ROOT'])
        scenes = SceneLoader(data/'navsim_logs/test', data/'sensor_blobs/test', SceneFilter(**spec), nav_data.sensor_config())
        assert set(scenes.tokens) == set(tokens)
        np.testing.assert_array_equal(logs, [scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
        out_dir = eval_root / 'navtest'
    else:
        p, plan, tokens = _load_hard_tokens(args.mode, eval_root)
        scenes = p.load_scenes(plan, True)
        out_dir = eval_root / 'navhard' / args.mode

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    ds = V4LSceneDataset(scenes, tokens, front_hw, other_hw)
    indices = list(range(rank, len(ds), world_size))
    loader = DataLoader(
        Subset(ds, indices),
        batch_size=int(cfg['per_device_batch_size']),
        shuffle=False,
        num_workers=int(cfg['workers']),
        pin_memory=True,
    )

    amp_bf16 = bool(cfg.get('amp_bf16', True))
    ids, poses, selected = [], [], []
    replay = []
    for idx_batch, x in loader:
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_bf16):
            bev = model.encode_bev(x, return_depth=False)
        with torch.amp.autocast(device_type='cuda', enabled=False):
            pred = model.planner_head(bev.float(), x['ego_status'].float(), x['command'].float())
        assert torch.isfinite(pred['score']).all() and torch.equal(pred['selected'], pred['score'].argmax(1))
        ids.extend(idx_batch.tolist())
        poses.append(pred['poses'].cpu().numpy())
        selected.append(pred['selected'].cpu().numpy())
        layer = pred['layers'][-1]
        # Preserve the native FP32 pool in the same atomic shard. No extra model invocation.
        extra = {k:pred[k] for k in ('score','z_safe','z_im','jerk_norm','progress','fixed','log_im')}
        extra.update(candidates=layer['traj_8'], controls=layer['z'], traj_40=layer['traj_40'])
        replay.append({k:v.cpu().numpy() for k,v in extra.items()})

    rank_tokens = [str(tokens[i]) for i in ids]
    write_arrays(
        out_dir / f'rank_{rank}.npz',
        tokens=np.array(rank_tokens),
        index=np.array(ids, dtype=np.int64),
        poses=np.concatenate(poses, axis=0),
        selected=np.concatenate(selected, axis=0),
        checkpoint_sha256=np.array(ckpt_sha),
        **{k:np.concatenate([b[k] for b in replay]) for k in replay[0]},
    )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        print(f'[V4-L export {args.mode}] done -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
