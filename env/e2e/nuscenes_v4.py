"""V4 on nuScenes. Keep the original eight control knots and default 64-way selection."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from env.e2e.nuscenes_data import NuScenesE2EDataset, CAMERAS
from env.e2e.nuscenes_v4_inputs import digest
from env.e2e.v3_data import read, save
from env.e2e.v4_runtime import setup, move
from env.e2e.v4_navtest import DEFAULT
from env.navsim.device_guard import verify_device_nodes
from env.navsim.visual_config import validate_visual_checkpoint
from mmdet3d.models.nuscenes_e2e_planner import NuScenesE2EPlanner
from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import V4PlannerHead


class Scenes(NuScenesE2EDataset):
    def __init__(self, cfg, inputs, split, depth=False):
        spec = read(cfg['dataset_config'])
        assert tuple(spec['cameras']) == CAMERAS and spec['history_frames'] == 4
        super().__init__(cfg['data'], cfg['cache'], split=split, load_depth=depth,
                         filter_incomplete_future=split == 'train')
        path = inputs / (split + '.npz')
        info = read(path.with_suffix('.json'))
        assert info['sha256'] == digest(path) and info['inputs_sha256'] == digest('env/e2e/nuscenes_v4_inputs.py')
        if int(os.environ['RANK']) == 0:
            assert info['records_sha256'] == digest(self.infos.path)
            assert info['index_sha256'] == digest(self.infos.path.with_suffix('.record_index.npz'))
        with np.load(path) as data:
            self.meta = dict(data)
        assert self.meta['token'].tolist() == self.tokens
        assert len(self) == (23930 if split == 'train' else 6019)
        if split == 'train':
            np.testing.assert_array_equal(np.flatnonzero(self.meta['valid'].all(1)), self.active_indices)
            with np.load(inputs/'val.npz') as val:
                for k in ('scene','token'):
                    assert set(self.meta[k]).isdisjoint(val[k])

    def __getitem__(self, item):
        x, y = super().__getitem__(item)
        idx = self.active_indices[item]
        m = self.meta
        assert np.array_equal(y['target'][:, :2].numpy(), m['target'][idx])
        assert np.array_equal(y['fut_valid'].numpy(), m['valid'][idx])
        assert np.array_equal(x['command'][[0, 2, 1]].numpy(), m['command'][idx, :3])
        x['ego_status'] = torch.from_numpy(m['ego'][idx])
        x['command'] = torch.from_numpy(m['command'][idx])
        y['offset'] = torch.from_numpy(m['offset'][idx])
        y['index'] = torch.tensor(idx)
        if self.split == 'val':
            y = {k:y[k] for k in ('target','fut_valid','offset','index')}
        return x, y


def sensor_displacement(poses, offset):
    """Convert rear-axle SE2 to converter's LiDAR displacement, preserving the common origin."""
    yaw = poses[..., 2]
    dx, dy = offset[:, None, None].unbind(-1)
    c, s = yaw.cos() - 1., yaw.sin()
    shift = torch.stack((c*dx - s*dy, s*dx + c*dy), -1)
    return poses[..., :2] + shift


def model_and_identity(a, cfg):
    src, spec = read(cfg['source_config']), read(cfg['dataset_config'])
    assert cfg['state'] == 'past_can_or_frame_start_can' and cfg['output'] == 'lidar_displacement'
    assert cfg['horizon'] == 6 and cfg['seed'] == 0 and cfg['batch'] == 8 and cfg['world'] == 4
    assert src['planner'] == 'V4' and src['energy'] == DEFAULT and not src['use_aux_heads']
    # Both encoders instantiate NativeLSS() directly. Only NAVSIM serializes its constants.
    projection = dict(type='NativeLSS', downsample=16, input_size=[256, 704], grid_config=spec['grid_config'])
    assert src['model'] == dict(spec['model'], forward_projection=projection)
    for key in ('normalize_cfg','grid_config','align_prev_bev','detach_history'):
        assert src[key] == spec[key]
    release = read(Path(src['work_dir'])/'gate_b/release.json')
    assert digest(cfg['source_config']) == release['config_sha256']
    assert digest(src['control_anchors']) == release['anchor_sha256']
    for k, sha in release['source_sha256'].items():
        assert digest(k) == sha, k
    with np.load(src['control_anchors']) as f:
        anchors = torch.from_numpy(f['anchors'])
    model = NuScenesE2EPlanner(cfg['dataset_config'], torch.zeros_like(anchors))
    model.planner_head = V4PlannerHead(model.planner_head, anchors, src['energy'])
    meta = read(a.checkpoint.with_suffix('.json'))
    assert digest(a.checkpoint) == meta['sha256']
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ck['config'] == src:
        validate_visual_checkpoint(ck)
        assert ck['identity'] == release and ck['epoch'] == meta['epoch']
        assert ck['step'] == 2660 * ck['epoch']
    else:
        assert ck['config'] == cfg and ck['source_release'] == release
        assert ck['adapter_sha256'] == digest(__file__)
    assert ck['step'] == ck['ema_updates'] == meta['step']
    expected = model.planner_head.z0.clone()
    model.load_state_dict(ck['ema'], strict=True)
    torch.testing.assert_close(model.planner_head.z0, expected, rtol=0, atol=0)
    identity = dict(checkpoint=str(a.checkpoint), checkpoint_sha256=meta['sha256'],
                    epoch=ck['epoch'], step=ck['step'], key='ema', config=cfg,
                    config_sha256=digest(a.config), source_release=release['snapshot'],
                    sources={k:digest(k) for k in (cfg['source_config'], cfg['dataset_config'],
                             'env/e2e/nuscenes_v4.py', 'env/e2e/nuscenes_data.py', 'env/e2e/nuscenes_v4_inputs.py',
                             'mmdet3d/models/nuscenes_e2e_planner.py')})
    return model, identity


@torch.no_grad()
def infer(model, batch, device):
    x, y = move(batch, device)
    pred = model(x, return_details=True)
    poses = pred['layers'][-1]['traj_8']
    xy = sensor_displacement(poses[:, :, :6], y['offset'])
    pick = pred['selected']
    row = torch.arange(len(pick), device=device)
    assert torch.equal(poses[row,pick], pred['poses'])
    out = {k:pred[k] for k in ('score','selected','fixed','log_im','z_safe','z_im')}
    out.update(poses64=poses, layer2_traj=xy, target=y['target'], valid=y['fut_valid'], index=y['index'],
               poses=torch.cat([xy[row,pick], pred['poses'][:, :6, 2:]], -1), offset=y['offset'],
               command=x['command'], ego=x['ego_status'])
    values = {k:v.cpu().numpy() for k,v in out.items()}
    assert all(np.isfinite(v).all() for v in values.values())
    np.testing.assert_array_equal(values['selected'], (values['fixed'] + .1 * values['log_im']).argmax(1))
    return values


@torch.no_grad()
def evaluate(a):
    cfg = read(a.config)
    device, proof = setup()
    rank = device.index
    assert int(os.environ['RANK']) == rank and int(os.environ['WORLD_SIZE']) == 4
    dist.init_process_group('nccl')
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    print('device', rank, proof, torch.cuda.mem_get_info(), flush=True)
    ds = Scenes(cfg, a.inputs, 'val')
    model, identity = model_and_identity(a, cfg)
    model.to(device).eval()
    identity['val_sha256'] = digest(a.inputs/'val.npz')
    if rank == 0:
        save(a.out/'identity.json', identity)
    if a.reference:
        from env.e2e.v4_data import V4Dataset
        src = read(cfg['source_config'])
        val = V4Dataset(src, 'val')
        probe = list(range(rank,32,4))
        x, _ = next(iter(DataLoader(val, sampler=probe, batch_size=8)))
        model.num_cameras = 8
        pred = model({k:v.to(device) for k,v in x.items()}, return_details=True)
        model.num_cameras = 6
        with np.load(Path(src['eval_dir'])/f"epoch_{identity['epoch']}"/'candidates.npz') as ref:
            np.testing.assert_array_equal(pred['selected'].cpu().numpy(), ref['selected'][probe])
            err = np.abs(pred['layers'][-1]['traj_8'].cpu().numpy() - ref['poses'][probe]).max()
            assert err < 1.e-4
            proof['navsim_max_abs'] = float(err)
        del pred, x, val
    indices = range(rank, len(ds), 4)
    loader = DataLoader(ds, batch_size=8, sampler=indices, num_workers=cfg['workers'],
                        prefetch_factor=2, pin_memory=True)
    start, parts = time.monotonic(), []
    for i, batch in enumerate(loader):
        output = infer(model, batch, device)
        if i == 0:
            x, y = batch
            # Recompute the lever arm with explicit CPU rotation matrices.
            p = output['poses64'][:, :, :6].astype(np.float64)
            c, s = np.cos(p[...,2]), np.sin(p[...,2])
            R = np.stack([c,-s,s,c], -1).reshape(*s.shape,2,2)
            lever = y['offset'].numpy()[:,None,None]
            check = p[...,:2] + (R @ lever[...,None])[...,0] - lever
            np.testing.assert_allclose(check, output['layer2_traj'], atol=1e-5, rtol=0)
            proof.update(first_indices=output['index'].tolist(), first_nodes=verify_device_nodes(),
                         first_max_error_m=float(np.abs(check-output['layer2_traj']).max()))
            save(a.out/f'probe{rank}.json', proof)
            dist.barrier()
            print('probe_ok',rank,proof,flush=True)
        parts.append(output)
        if i % 25 == 0:
            print('batch', rank, i+1, len(loader), time.monotonic()-start, flush=True)
    data = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    np.testing.assert_array_equal(data['index'], list(indices))
    data.update(token=ds.meta['token'][data['index']], scene=ds.meta['scene'][data['index']])
    path = a.out/f'rank{rank}.npz'
    with path.open('xb') as f:
        np.savez(f, **data)
    save(path.with_suffix('.json'), dict(**identity, samples=len(indices), seconds=time.monotonic()-start,
                                        proof=proof, end_nodes=verify_device_nodes(), sha256=digest(path)))
    dist.barrier()
    dist.destroy_process_group()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','inputs','out'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--reference', action='store_true')
    return p


if __name__ == '__main__':
    evaluate(options().parse_args())
