"""V5-D fixed contracts, deterministic FP32 and physical PPU identity checks."""
from pathlib import Path

import numpy as np
import torch

from env.e2e import v5b_common as base
from env.e2e.v5b_common import (HEADS, SPLITS, check_outputs, epoch_indices, gate_indices, move,
                                read, save, sha, verify_device_nodes)

CONFIG = Path('configs/e2e/navsim_v5d_surf_field.json')
WORK = Path('work_dirs/e2e/navsim_v5d_surf_field')
EVAL = Path('eval_results/e2e/navsim_v5d_surf_field')
CACHE = WORK/'cache'


def config(path=CONFIG):
    cfg = read(path)
    ref = read('configs/e2e/navsim_v5c_latent.json')
    ref.pop('verified_sha256')
    ref.update(planner='V5-D', work_dir=str(WORK), eval_dir=str(EVAL), cache_dir=str(CACHE),
               tf32_matmul=False, tf32_cudnn=False, val_batch=8)
    ref['teachers'].update(dino_hw=[576, 1024], dpt_hw=[36, 64], coarse_hw=[18, 32], shell_hw=[72, 128])
    if cfg != ref or Path(path).resolve() != CONFIG.resolve():
        raise ValueError('V5-D schedule or input contract changed')
    if sha(cfg['control_anchors']) != cfg['anchors_sha256']:
        raise ValueError('V4 anchor mismatch')
    return cfg


def sources():
    files = [CONFIG, Path('configs/e2e/navsim_v5c_latent.json'), Path('env/navsim-env.sh'),
             Path('env/ppu-env.sh'), HEADS/'surface_field_v5d.py', HEADS/'surf_field_v5d_head.py']
    files.extend(sorted(Path('env/e2e').glob('*v5d*.py')))
    files.extend([Path('env/e2e/v5d_run.sh'), Path('env/e2e/v5c_val.py'), Path('env/e2e/v5c_train.py'),
                  Path('env/e2e/v5c_common.py')])
    return {**base.source_hashes(), **{str(p): sha(p) for p in files}}


def require_units():
    proof = read(WORK/'units.json')
    if (not proof['passed'] or proof['sources'] != sources() or len(set(proof['tests'])) < 9
            or (WORK/'units.exit').read_text().strip() != '0'):
        raise RuntimeError('Incomplete or stale V5-D CPU tests')


def precision():
    base.precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.mha.set_fastpath_enabled(False)


def setup():
    device, proof = base.setup()
    precision()
    proof.update(tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                 math_only=torch.backends.cuda.math_sdp_enabled() and not (
                     torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled()
                     or torch.backends.cuda.cudnn_sdp_enabled()))
    return device, proof


def verify_proofs(peers, *, teacher=False):
    expected = read('work_dirs/navsim/v2a/physical_device_guard.json')['per_rank']
    nodes = {f'/dev/alixpu_ppu{i}' for i in range(4, 8)}
    return len(peers) == 4 and all(
        p['physical'] == i+4 and p['uuid'] == expected[i]['uuid'] and p['physical_guard']
        and set(p['nodes']) == nodes and p['native_device_count'] == 4 and p['deterministic']
        and not p['tf32_matmul'] and not p['tf32_cudnn'] and p['math_only'] == (not teacher) and p['peak_gib'] < 85.
        for i, p in enumerate(peers))


def planner_type():
    base.planner_type()
    from directe2e_heads.surf_field_v5d_head import SurfFieldV5DHead
    return SurfFieldV5DHead


def build(cfg):
    with np.load(cfg['control_anchors'], allow_pickle=False) as anchors:
        z0 = torch.from_numpy(anchors['z0'])
    net = planner_type()(read(cfg['v4_config'])['energy'], z0)
    if len(net.encoder.layers) != 3 or net.planner.reader is net.scorer.reader:
        raise ValueError('V5-D attention sharing changed')
    return net
