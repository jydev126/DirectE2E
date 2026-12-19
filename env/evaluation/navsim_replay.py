"""Guarded, normal-input NAVSIM validation inference with fixed-proposal BEV gradients."""
import argparse
import base64
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import binding, load_shard, read
from env.evaluation.navsim_contract import (
    LISTWISE, load_validation, quality_names, validate_checkpoint, validate_config,
)
from env.runtime import ROOT, atomic_json, digest


def setup(device):
    # launch_v2a.sh sets the four-card mask. Narrow it *before* importing Torch.
    if device not in ('4', '5', '6', '7'):
        raise ValueError('需要指定一张物理 PPU 4–7')
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    from env.navsim.device_guard import initialize_guard, verify_device_nodes

    proof = initialize_guard(expected_count=1)
    torch.cuda.set_device(0)
    ref = read(ROOT / 'work_dirs/navsim/v2a/physical_device_guard.json')['per_rank']
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    if (verify_device_nodes() != ['/dev/alixpu_ppu' + device]
            or not any(r['physical'] == int(device) and r['uuid'] == uuid for r in ref)):
        raise RuntimeError('NAVSIM 回放设备与指定物理卡不一致')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return dict(**proof, physical=int(device), uuid=uuid)


def load_planner(path, cfg, checkpoint, key, sha):
    import torch
    from env.navsim.visual_config import validate_visual_checkpoint
    from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A

    cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_checkpoint(cp, cfg, checkpoint, key)
    validate_visual_checkpoint(cp)
    state = cp[key]
    planner = cfg.get('planner')
    if planner:
        if (read(checkpoint.with_suffix('.json'))['sha256'] != sha
                or digest(path) != cp['identity']['config_sha256']):
            raise ValueError('NAVSIM 训练记录与权重或配置不匹配')
        anchor = Path(cfg['control_anchors']) if planner == 'V4' else Path(cfg['cache']) / 'navtrain_anchors_64_disp.npy'
        if digest(anchor) != cp['identity']['anchor_sha256']:
            raise ValueError('NAVSIM 锚点与训练记录不匹配')
    if planner == 'V4':
        with np.load(anchor) as f:
            controls = torch.from_numpy(f['anchors'])
        anchors = torch.zeros_like(controls)
    else:
        anchors = state['planner_head.anchors_64_disp']
    model = NavsimPlannerV2A(path, anchors, auxiliary=False, scoring_mode='expected_pdms')
    if planner == 'V4':
        from mmdet3d.models.fbbev.planner_head.navsim_v4_planner_head import V4PlannerHead
        model.planner_head = V4PlannerHead(model.planner_head, controls, cfg['energy'], cfg['use_truncated_diffusion'])
    elif planner == 'V3-A':
        from mmdet3d.models.fbbev.planner_head.navsim_v3_planner_head import V3PlannerHead
        model.planner_head = V3PlannerHead(model.planner_head, cfg['energy'], cfg['use_truncated_diffusion'])
    elif cfg.get('use_aux_heads', True):
        # Match the historical V2-A Agent. Training-only auxiliary heads are absent.
        state = {k: v for k, v in state.items() if not k.startswith('aux_heads.')}
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().cuda()


def load_models(meta, data, identity):
    import torch

    path, cp = Path(meta['config']), Path(meta['checkpoint'])
    if path.name != meta['model']:
        raise ValueError('NAVSIM 配置名不一致')
    cfg = validate_config(path)
    sha, key = digest(cp), meta['weight_key']
    identity.update(checkpoint_sha256=sha, resolved_config=json.dumps(cfg, sort_keys=True),
                    quality_names=quality_names(path.name))
    scorer = None
    if path.name == LISTWISE:
        from mmdet3d.models.fbbev.planner_head.navsim_listwise_scorer import NavsimListwiseScorer
        if (data['identity_sha256'] != cfg['stage1_identity']
                or meta['manifest_sha256'] != cfg['val_manifest_sha256']):
            raise ValueError('Listwise 验证清单与冻结底座不一致')
        ck = torch.load(cp, map_location='cpu', weights_only=True)
        validate_checkpoint(ck, cfg, cp, key, listwise=True)
        scorer = NavsimListwiseScorer(cfg['command_dropout'])
        scorer.load_state_dict(ck[key], strict=True)
        scorer.requires_grad_(False).eval().cuda()
        frozen = data['identity']
        path, cp, key = Path(frozen['config']), Path(frozen['checkpoint']), frozen['weights']
        sha = digest(cp)
        if (key != 'ema' or cp.name != 'epoch_8.pth' or path.name != 'navsim_depth.json'
                or frozen['files'][str(cp)] != sha or frozen['files'][str(path)] != digest(path)
                or ck['frozen_checkpoint'] != 'epoch_8.pth EMA'):
            raise ValueError('Listwise 必须使用原 Depth 第 8 轮 EMA')
        cfg = validate_config(path)
        identity.update(generator_sha256=sha, generator_checkpoint=str(cp), generator_key=key)
    torch.backends.cuda.matmul.allow_tf32 = cfg['tf32_matmul']
    torch.backends.cudnn.allow_tf32 = cfg['tf32_cudnn']
    return load_planner(path, cfg, cp, key, sha), scorer, cfg


def canonical_reader(meta, data, identity, indices):
    """Use the same immutable 64 poses as Listwise validation, without reading scores."""
    root = Path(read(meta['config'])['stage1_root']) / 'raw/val'
    size = data['shard_size']
    expected = binding(meta['manifest'])
    paths = {sid: root / f'shard_{sid:05d}.npz' for sid in {i // size for i in indices}}
    hashes = {str(p): read(p.with_suffix('.json'))['sha256'] for p in paths.values()}
    identity['canonical_sha256'] = hashes

    @lru_cache(maxsize=2)
    def shard(sid):
        tokens = [r['token'] for r in data['records'][sid * size:(sid + 1) * size]]
        path = paths[sid]
        payload = load_shard(path, expected, tokens)
        if payload is None or read(path.with_suffix('.json'))['sha256'] != hashes[str(path)]:
            raise ValueError('Listwise 候选缓存不完整或发生改变')
        return payload

    def get(index, features, target, b):
        sid, offset = divmod(index, size)
        a = shard(sid)
        for k, v in [('target', target), ('command', features['command']), ('ego_status', features['ego_status'])]:
            if not np.array_equal(a[k][offset], v[b].numpy()):
                raise ValueError(f'Listwise 验证输入不匹配 {index} {k}')
        return a['poses64'][offset]
    return get


def attribution_batch(bev, selected):
    """The eval head is sample-independent. Each sum gives one gradient per sample."""
    import torch

    maps = []
    for axis in range(2):
        terms = []
        for t in range(8):
            grad, = torch.autograd.grad(selected[:, t, axis].sum(), bev, retain_graph=(axis, t) != (1, 7))
            terms.append(torch.linalg.vector_norm(grad * bev.detach(), dim=1))
        maps.append(torch.stack(terms).mean(0))
    grids = torch.stack(maps, dim=1).cpu().numpy().astype('<f4', copy=False)
    if grids.shape != (len(bev), 2, 128, 128) or not np.isfinite(grids).all():
        raise ValueError('NAVSIM 归因数据异常')
    return grids


def predict(model, scorer, x, canonical, records, saved, batch_size):
    import torch
    from env.e2e.listwise_runtime import online_poses
    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling

    x = {k: v.cuda(non_blocking=True) for k, v in x.items()}
    size = len(records)
    # Eval layers are sample-independent. Keep the validation kernel shapes even at
    # log boundaries, discarding all padding before publishing trajectories.
    if size < batch_size:
        x = {k: torch.cat([v, v[-1:].expand(batch_size-size, *v.shape[1:])]) for k, v in x.items()}
    with torch.no_grad():
        bev = model.encode_bev(x)
        if scorer is None:
            out = model.planner_head(bev, x['ego_status'], x['command'])
            last = out['layers'][-1]
            poses = last['poses'] if 'poses' in last else online_poses(out)
            proposals = poses[:size].cpu().numpy()
            logits = out['z_safe']
        else:
            out = scorer(bev[:size], torch.from_numpy(canonical).cuda(), x['ego_status'][:size], x['command'][:size])
            logits = out['z_sub']
            proposals = canonical
    chosen = out['selected'][:size].cpu().tolist()
    indices = chosen if saved is None else [r['selected_index'] for r in saved]
    if (any(type(i) is not int or not 0 <= i < 64 for i in indices)
            or proposals.shape != (len(records), 64, 8, 3) or not np.isfinite(proposals).all()
            or not torch.isfinite(logits).all() or not torch.isfinite(out['score']).all()):
        raise ValueError('NAVSIM 候选轨迹或打分无效')
    if scorer is None:
        np.testing.assert_array_equal(proposals[np.arange(len(records)), chosen], out['poses'][:size].cpu().numpy())
    batch = torch.arange(len(records), device=bev.device)
    idx = torch.as_tensor(indices, device=bev.device)
    probs = logits[batch, idx].detach().sigmoid().cpu().numpy()
    # Use native no-grad scoring above. The deterministic adjoint is only
    # needed to differentiate the generator at the fixed proposal indices.
    bev = bev.detach().requires_grad_(True)
    with DeterministicSampling():
        layers = model.planner_head(bev, x['ego_status'], x['command'])['layers']
    selected = layers[-1]['traj'][batch, idx]
    xy = selected.detach().cpu().numpy()
    errors = np.abs(xy - proposals[np.arange(len(records)), indices, :, :2]).max(axis=(1, 2))
    if not np.isfinite(errors).all() or errors.max() > .005:
        raise ValueError(f'生成器与选中轨迹偏差过大 {errors.max()} m')
    grids = attribution_batch(bev, selected)
    for b, rec in enumerate(records):
        k = indices[b]
        heat = dict(index=rec['index'], token=rec['token'], selectedIndex=k, modelSelectedIndex=chosen[b],
                    gridToEgo=[1., 0., 0., 1., 0., 0.], pathError=float(errors[b]),
                    raw=base64.b64encode(grids[b].tobytes()).decode('ascii'))
        row = dict(index=rec['index'], token=rec['token'], log=rec['log'],
                   proposals=proposals[b, ..., :2].tolist(), proposal_yaws=proposals[b, ..., 2].tolist(),
                   selected_index=k, quality_probs=probs[b].tolist(),
                   conditions=dict(normal=proposals[b, k, :, :2].tolist()))
        if saved is not None:
            for name, tol in [('proposals', .05), ('quality_probs', .002)]:
                np.testing.assert_allclose(row[name], saved[b][name], rtol=0, atol=tol)
            np.testing.assert_allclose(xy[b], saved[b]['conditions']['normal'], rtol=0, atol=.005)
        yield row, heat


def inputs(meta, data):
    cache = Path(meta['navsim_cache'])
    paths = [*sorted((ROOT / 'mmdet3d').rglob('*.py')), Path(meta['manifest']), Path(data['identity']['index']),
             *(cache / p for p in ('release.json', 'rows.json', 'pseudo.npy', 'pseudo_valid.npy', 'targets.npy')),
             *(ROOT / p for p in ('env/runtime.py', 'env/navsim/data.py', 'env/navsim/visual_config.py',
               'env/navsim/device_guard.py', 'env/navsim/launch_v2a.sh', 'env/e2e/listwise_runtime.py',
               'env/e2e/listwise_cache.py', 'env/evaluation/navsim_replay.py', 'env/evaluation/navsim_contract.py',
               'env/evaluation/replay_attribution.py', 'env/evaluation/bev_attribution.py'))]
    hashes = {str(p): digest(p) for p in paths}
    if hashes[data['identity']['index']] != data['identity']['files'][data['identity']['index']]:
        raise ValueError('NAVSIM 验证索引已改变')
    return hashes


def run(job, rank, shards, recompute=None):
    from torch.utils.data import DataLoader
    from env.evaluation.replay_attribution import save_attribution
    from env.navsim.data import NavtrainDataset

    meta = read(job / 'job.json')
    data, logs = load_validation(meta['manifest'], meta['manifest_sha256'])
    scope = meta.get('scope')
    available = [scope] if scope else list(logs)
    if meta['dataset'] != 'NAVSIM' or not 0 <= rank < shards <= len(available):
        raise ValueError('NAVSIM 任务或分片不匹配')
    if recompute and recompute not in available:
        raise ValueError('场景不在任务范围内')
    scenes = [recompute] if recompute else available[rank::shards]
    identity = {k: meta[k] for k in ('dataset', 'config', 'model', 'checkpoint', 'weight_key',
                                     'manifest', 'manifest_sha256', 'navsim_cache', 'scope')}
    identity.update(input_sha256=inputs(meta, data), data_root=data['identity']['data_root'])
    model, scorer, cfg = load_models(meta, data, identity)
    dataset = NavtrainDataset(data['identity']['index'], identity['data_root'], 'val')
    if len(dataset) != len(data['records']):
        raise ValueError('NAVSIM 验证索引覆盖不完整')
    canonical = None
    if scorer is not None:
        canonical = canonical_reader(meta, data, identity, [r['index'] for s in available for r in logs[s]])
    batch_size = binding(meta['manifest'])['batch_size'] if scorer else cfg['per_device_batch_size']
    identity['batch_size'] = batch_size
    if recompute:
        if identity != read(job / 'identity-0.json'):
            raise ValueError('原回放与当前模型、数据或代码不匹配')
        saved = read(job / 'predictions' / f'{recompute}.json')
        if len(saved) != len(logs[recompute]):
            raise ValueError('回放预测缺帧')
    else:
        atomic_json(job / f'identity-{rank}.json', identity)

    class ReplayInputs:
        def __getitem__(self, index):
            token, history, target = dataset.record(index)
            return token, *dataset.sample(token, history, target)

    batches = [(scene, start, logs[scene][start:start + batch_size]) for scene in scenes
               for start in range(0, len(logs[scene]), batch_size)]
    sampler = [[r['index'] for r in records] for _, _, records in batches]
    loader = DataLoader(ReplayInputs(), batch_sampler=sampler, num_workers=2, prefetch_factor=1)
    rows, frames = [], []
    for (scene, start, records), (tokens, x, gt) in zip(batches, loader, strict=True):
        old = saved[start:start+len(records)] if recompute else None
        for b, rec in enumerate(records):
            if tokens[b] != rec['token'] or old and (old[b]['token'], old[b]['index']) != (rec['token'], rec['index']):
                raise ValueError('NAVSIM 图像索引与清单不一致')
        poses = np.stack([canonical(r['index'], x, gt, b) for b, r in enumerate(records)]) if canonical else None
        outputs = predict(model, scorer, x, poses, records, old, batch_size)
        for b, (row, heat) in enumerate(outputs):
            row.update(scene=scene, gt=gt[b, :, :2].tolist(), gt_yaws=gt[b, :, 2].tolist())
            rows.append(row)
            frames.append(heat)
        if len(rows) == len(logs[scene]):
            dest = job / 'predictions' / f'{scene}.json'
            if not recompute and dest.exists():
                raise FileExistsError(dest)
            save_attribution(job, scene, frames, cfg, identity)
            if not recompute:
                atomic_json(dest, rows)
            print(scene, records[0]['log'], len(rows), 'frames', flush=True)
            rows, frames = [], []
    if rows:
        raise ValueError('分片未覆盖完整日志')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--device', required=True, choices=list('4567'))
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--recompute', metavar='SCENE')
    a = p.parse_args()
    if not a.recompute and (a.job / f'identity-{a.rank}.json').exists():
        raise FileExistsError('请使用新的推理目录')
    proof = setup(a.device)
    if not a.recompute:
        atomic_json(a.job / f'device-{a.rank}.json', proof)
    run(a.job, a.rank, a.shards, a.recompute)
