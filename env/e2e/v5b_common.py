"""Shared contracts for V5-B. Do not import the OpenMMLab model registry."""
import os
from pathlib import Path
import random
import sys
from types import ModuleType

import numpy as np
import torch

from env.e2e.listwise_cache import read, digest as sha, atomic_json as save
from env.navsim.device_guard import initialize_guard, verify_device_nodes

CONFIG = Path('configs/e2e/navsim_v5b_shell.json')
WORK = Path('work_dirs/e2e/navsim_v5b_shell')
EVAL = Path('eval_results/e2e/navsim_v5b_shell')
HEADS = Path('mmdet3d/models/fbbev/planner_head')
V4_SHA = 'bf3a9bdd51140004358631190a221444f2e175cb467eeb8a3398ab182aec5ba3'
STEPS = 31920
SPLITS = dict(train=85109, val=18179)


def config(path=CONFIG):
    cfg = read(path)
    if (cfg['planner'] != 'V5-B' or cfg['work_dir'] != str(WORK) or cfg['eval_dir'] != str(EVAL)
            or cfg['v4_config'] != 'configs/e2e/navsim_v4_kinematic.json' or cfg['v4_ema_sha256'] != V4_SHA
            or cfg['gate_frames'] != 3200 or cfg['peak_gib'] != 85 or cfg['epochs'] != 12
            or cfg['per_device_batch_size'] != 8 or cfg['global_batch_size'] != 32
            or cfg['teachers']['dino_hw'] != [512, 896] or cfg['teachers']['dp_channels'] != 384
            or cfg['teachers']['dino_batch_images'] % 8 or cfg['teachers']['dino_batch_images'] < 16):
        raise ValueError('V5-B architecture, resources or paths changed')
    v4 = read(cfg['v4_config'])
    for k in ('index', 'manifests', 'seed', 'amp', 'deterministic', 'tf32_matmul', 'tf32_cudnn',
              'epochs', 'per_device_batch_size', 'global_batch_size', 'lr', 'backbone_lr',
              'weight_decay', 'warmup_steps', 'grad_clip', 'ema_decay', 'minimum_lr_ratio'):
        if cfg[k] != v4[k]:
            raise ValueError(f'Unexpected V4 setting: {k}')
    if cfg['loss_weights'] != {k: v for k, v in v4['loss_weights'].items() if k != 'depth'}:
        raise ValueError('V4 planning weights changed')
    return cfg


def source_hashes(path=CONFIG):
    files = [Path(path), Path('configs/e2e/navsim_v4_kinematic.json')]
    files.extend(HEADS/name for name in (
        'perspective_shell_v5b_head.py', 'ego3d_rope_v5_head.py', 'kinematic_bicycle.py',
        'navsim_v4_planner_head.py', 'navsim_v3_planner_head.py', 'navsim_mmp_head.py',
        'physical_potential_losses.py', 'navsim_losses.py', 'v3_sampling.py', 'mmp_geometry.py',
        'navsim_listwise_scorer.py'))
    files.extend(Path('env/e2e')/name for name in (
        'build_v5b_cache.py', 'v5b_common.py', 'v5b_train.py', 'v5b_val.py', 'v5b_navtest.py',
        'v5b_run.sh', 'v5b_accept.sh', 'test_v5b.py', 'v4_data.py', 'v3_data.py', 'v4_gate.py',
        'v3_official.py', 'listwise_cache.py', 'navsim_scorer_experiments.py', 'navsim_epdms.py',
        'navsim_epdms_reference.py', 'summarize_v4_navtest.py', 'summarize_navsim_epdms.py'))
    files.extend(Path('env/navsim')/name for name in (
        'data.py', 'v2a_data.py', 'device_guard.py', 'device_guard.c', 'launch_v2a.sh',
        'training_monitor.py', 'eval_all64_pdms.py'))
    return {str(f.resolve().relative_to(Path.cwd())): sha(f) for f in files}


def require_units(path):
    proof = read(WORK/'units.json')
    if (not proof['passed'] or proof['tests'] != len(proof['names']) or proof['tests'] < 23
            or proof['sources'] != source_hashes(path)
            or proof['raw_audit'] != sha(WORK/'raw_audit.json')
            or not proof['pytorch']['selection_verified'] or proof['teacher_max_error'] >= 1e-3):
        raise RuntimeError('Missing, stale or failed CPU regression suite')
    return proof


def planner_type():
    if 'directe2e_heads' not in sys.modules:
        package = ModuleType('directe2e_heads')
        package.__path__ = [str(HEADS.resolve())]
        sys.modules[package.__name__] = package
    from directe2e_heads.perspective_shell_v5b_head import PerspectiveShellV5BHead
    return PerspectiveShellV5BHead


def audit(model):
    names = {}
    for name, module in model.named_modules():
        kind = type(module).__module__ + '.' + type(module).__name__
        if any(tag in (name+'.'+kind).lower() for tag in
               ('mmcv', 'bev', 'deform', 'backbone', 'fpn', 'lss', 'conv2d', 'conv3d')):
            raise ValueError(f'Unexpected spatial module {name} {kind}')
        names[name] = kind
    if (sum(k.endswith('.Ego3DCrossAttention') for k in names.values()) != 5
            or sum(k.endswith('.PerspectiveShellSampler') for k in names.values()) != 1):
        raise ValueError('Expected five global interfaces and one shared sampler')
    return names


def precision():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)


def setup():
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7' or os.environ.get('WORLD_SIZE') != '4'
            or os.environ.get('LOCAL_WORLD_SIZE') != '4'):
        raise RuntimeError('Use four workers on physical devices 4-7')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    proof = initialize_guard()
    rank = int(os.environ['LOCAL_RANK'])
    if not 0 <= rank < 4 or int(os.environ['RANK']) != rank:
        raise RuntimeError('Unexpected rank mapping')
    expected = read('work_dirs/navsim/v2a/physical_device_guard.json')['per_rank'][rank]
    props = torch.cuda.get_device_properties(rank)
    if (rank, rank + 4, str(props.uuid)) != (expected['logical'], expected['physical'], expected['uuid']):
        raise RuntimeError('Physical PPU identity mismatch')
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    precision()
    return device, dict(**proof, nodes=verify_device_nodes(), physical=rank+4, uuid=str(props.uuid),
                        deterministic=torch.are_deterministic_algorithms_enabled(),
                        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                        tf32_cudnn=torch.backends.cudnn.allow_tf32)


def verify_proofs(peers):
    expected = read('work_dirs/navsim/v2a/physical_device_guard.json')['per_rank']
    nodes = {f'/dev/alixpu_ppu{i}' for i in range(4, 8)}
    return len(peers) == 4 and all(
        p['physical'] == i+4 and p['uuid'] == expected[i]['uuid'] and p['physical_guard']
        and set(p['nodes']) == nodes and p['native_device_count'] == 4 and p['deterministic']
        and p['tf32_matmul'] and p['tf32_cudnn'] and p['peak_gib'] < 85.
        for i, p in enumerate(peers))


def epoch_indices(epoch):
    order = torch.randperm(85109, generator=torch.Generator().manual_seed(epoch)).tolist()
    return order + order[:(-len(order)) % 32]


def gate_indices():
    return epoch_indices(0)[:3200]


def move(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def check_outputs(pred):
    values = [v for v in pred.values() if torch.is_tensor(v)]
    values.extend(v for layer in pred['layers'] for v in layer.values())
    return torch.stack([torch.isfinite(v.detach()).all() for v in values]).all()

