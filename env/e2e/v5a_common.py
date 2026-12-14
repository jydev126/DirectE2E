"""Physical PPU check shared by both stages. No MMCV imports."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from env.navsim.device_guard import initialize_guard, verify_device_nodes


def setup():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise RuntimeError('Unexpected PPU mask')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    proof = initialize_guard()
    rank = int(os.environ.get('LOCAL_RANK', 0))
    if not 0 <= rank < 4 or int(os.environ.get('RANK', 0)) != rank:
        raise RuntimeError('Unexpected worker rank')
    expected = json.loads(Path('work_dirs/navsim/v2a/physical_device_guard.json').read_text())['per_rank'][rank]
    props = torch.cuda.get_device_properties(rank)
    if (rank, rank + 4, str(props.uuid)) != (expected['logical'], expected['physical'], expected['uuid']):
        raise RuntimeError('Physical PPU identity mismatch')
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(26.9 * 2**30 / props.total_memory, device)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    np.random.seed(0)
    return device, dict(**proof, nodes=verify_device_nodes(), physical=rank + 4, uuid=str(props.uuid))


def planner_type():
    # Load the existing pure Torch planning sources as a namespace package.
    # The historical parent package imports the entire OpenMMLab registry.
    import sys
    from types import ModuleType
    if 'directe2e_heads' not in sys.modules:
        root = Path(__file__).resolve().parents[2] / 'mmdet3d/models/fbbev/planner_head'
        package = ModuleType('directe2e_heads')
        package.__path__ = [str(root)]
        sys.modules[package.__name__] = package
    from directe2e_heads.ego3d_rope_v5_head import Ego3DRoPEV5Head
    return Ego3DRoPEV5Head


def audit(model):
    names = {}
    for path, module in model.named_modules():
        kind = type(module).__module__ + '.' + type(module).__name__
        key = (path + '.' + kind).lower()
        if any(tag in key for tag in ('mmcv', 'bev', 'deform', 'backbone', 'fpn', 'lss', 'conv2d')):
            raise RuntimeError(f'Forbidden spatial encoder: {path} {kind}')
        names[path] = kind
    if sum(k.endswith('.Ego3DCrossAttention') for k in names.values()) != 5:
        raise RuntimeError('Expected three generator and two scorer cross-attention layers')
    return names

