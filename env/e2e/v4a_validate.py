"""EMA checkpointing, ordered validation shards, best-model replay."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import distributed as dist

from env.e2e.v4a_data import V4ADataset, mixed_features
from env.e2e.v4a_policy import evaluation, read, root, save, sha
from env.e2e.v5a_val import update_curve
from env.navsim import data
from env.navsim.device_guard import verify_device_nodes


class ValImages(V4ADataset):
    def __getitem__(self, index):
        token, history, target = self.record(index)
        assert token == self.tokens[index]
        agent = data.AgentInput.from_scene_dict_list(history, self.blobs, data.HISTORY, data.sensor_config())
        features, _ = mixed_features(agent, self.hw)
        return features, index, target


def atomic_checkpoint(path, **state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)
    return sha(path)


@torch.no_grad()
def validate(model, loader, device, mode, name, digest):
    path = evaluation(mode)/name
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
        ade.append((output[..., :2]-target[..., :2]).norm(dim=-1).mean(-1).numpy())
    verify_device_nodes()
    tokens = [loader.dataset.tokens[i] for i in ids]
    np.savez(path/f'rank_{rank}.npz', tokens=tokens, index=ids, selected=np.concatenate(selected),
             poses=np.concatenate(poses), ade=np.concatenate(ade))
    dist.barrier()
    if rank == 0:
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_PORT', 'MASTER_ADDR'):
            cpu.pop(key, None)
        subprocess.run([sys.executable, '-Bu', '-m', 'env.e2e.v4a_val', '--mode', mode, '--epoch', name],
                       check=True, env=cpu)
        result = read(path/'metrics.json')
        assert result['slices']['all']['n'] == 18179 and sha(path/'scores.npz') == result['scores_sha256']
        result.update(checkpoint_sha256=digest)
        save(path/'metrics.json', result)
    dist.barrier()
    return read(path/'metrics.json')


def end_epoch(model, ema, opt, loader, device, cfg, epoch, step, writer, release):
    mode = cfg['backbone_mode']
    out = root(mode)/'train'
    rank = dist.get_rank()
    for buf in ema.buffers():
        dist.broadcast(buf, 0)
    digest = None
    if rank == 0:
        path = out/f'epoch_{epoch}.ckpt'
        digest = atomic_checkpoint(path, model=model.state_dict(), ema=ema.state_dict(),
                                   optimizer=opt.state_dict(), config=cfg, epoch=epoch, step=step,
                                   ema_updates=step, release=release)
        save(path.with_suffix('.json'), dict(epoch=epoch, step=step, sha256=digest))
    metrics = validate(ema, loader, device, mode, f'epoch_{epoch}', digest)
    if rank == 0:
        curve_path = out/'curve.json'
        curve = read(curve_path) if curve_path.exists() else []
        record = dict(epoch=epoch, step=step, **metrics)
        # V4 and V5-C both train all 12 epochs. Track V5's strict drops as a diagnostic.
        improved, _ = update_curve(curve, record)
        if improved:
            best_sha = atomic_checkpoint(out/'best.ckpt', ema=ema.state_dict(), config=cfg, epoch=epoch,
                                         step=step, val_score=record['val_score'], release=release)
            save(out/'best.json', dict(**record, sha256=best_sha))
        save(curve_path, curve)
        for key, value in metrics['metrics'].items():
            writer.add_scalar('val/'+key, value, step)
        writer.flush()
        print('validated', json.dumps(curve[-1]), flush=True)
    dist.barrier()


def replay_best(ema, loader, device, cfg, release):
    mode = cfg['backbone_mode']
    out = root(mode)/'train'
    best = read(out/'best.json')
    curve = read(out/'curve.json')
    path = out/'best.ckpt'
    if (len(curve) != cfg['epochs'] or best['epoch'] != max(curve, key=lambda row: row['val_score'])['epoch']
            or sha(path) != best['sha256']):
        raise ValueError('Invalid best EMA')
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['release'] == release and state['epoch'] == best['epoch'] and state['config'] == cfg
    ema.load_state_dict(state['ema'], strict=True)
    del state
    scores = validate(ema, loader, device, mode, 'best', best['sha256'])
    if dist.get_rank() == 0:
        base = evaluation(mode)/f"epoch_{best['epoch']}"/'scores.npz'
        assert sha(base) == best['scores_sha256']
        with np.load(base) as stored, np.load(evaluation(mode)/'best/scores.npz') as replay:
            for key in ('tokens', 'selected', 'poses', 'metrics'):
                np.testing.assert_array_equal(stored[key], replay[key])
        save(out/'completed.json', dict(reason='epoch_limit', epoch=len(curve), updates=curve[-1]['step'],
             best=best, replay_sha256=scores['scores_sha256'], full_replay_equal=True))
    dist.barrier()
