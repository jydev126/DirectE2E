"""V5-C contracts. The V5-B cache is a read-only input, including its integrity proof."""
from pathlib import Path

import torch

from env.e2e import v5b_common as base
from env.e2e.build_v5b_cache import CACHE, data_identity, frame_path
from env.e2e.v3_data import manifest
from env.e2e.v5b_common import (HEADS, SPLITS, STEPS, check_outputs, epoch_indices, gate_indices, move,
                                 precision, read, save, sha, verify_device_nodes, verify_proofs)

CONFIG = Path('configs/e2e/navsim_v5c_latent.json')
WORK = Path('work_dirs/e2e/navsim_v5c_latent')
EVAL = Path('eval_results/e2e/navsim_v5c_latent')
VERIFIED = 'd671baea910d904bcede5b820069d34003c5eb80fd1cf3ae1938f40e5df2a503'
WAIVER = WORK/'waiver.json'
GATE_COMMIT = '261a725a60386bd83101cf3acfed7c695f472bb5'
GATE_SHA = '2be481707e630e7c6556dba57e4d532934a85c7cd0a8f6a3bed3306c015aa440'
LAUNCH_FILES = {'env/e2e/v5c_'+name for name in ('common.py', 'train.py', 'val.py', 'run.sh')}


def config(path=CONFIG):
    cfg = read(path)
    # Keep the V4 schedule, loss weights, teachers and frame identity locked to V5-B.
    expected = dict(base.config(), planner='V5-C', work_dir=str(WORK), eval_dir=str(EVAL),
                    cache_dir=str(CACHE), verified_sha256=VERIFIED, workers=8, val_workers=6,
                    val_batch=32, oracle_epochs=[])
    if Path(path).resolve() != CONFIG.resolve() or cfg != expected:
        raise ValueError('Unexpected V5-C configuration')
    return cfg


def source_hashes(path=CONFIG):
    files = [Path(path), HEADS/'scene_latent_v5c_head.py']
    files.extend(Path('env/e2e')/name for name in (
        'v5c_common.py', 'v5c_train.py', 'v5c_val.py', 'v5c_navtest.py', 'test_v5c.py',
        'v5c_run.sh', 'v5c_accept.sh', 'v4_train.py', 'v4_navtest.py'))
    files.extend((Path('env/navsim-env.sh'), Path('env/ppu-env.sh')))
    return {**base.source_hashes(), **{str(f.resolve().relative_to(Path.cwd())): sha(f) for f in files}}


def tested_sources(live):
    """Verify the deployment against the frozen gate before comparing the original CPU/batch proofs."""
    if not WAIVER.exists():
        return live
    spec = read(WAIVER)
    gate = WORK/'gate/summary.json'
    if (spec['gate_commit'] != GATE_COMMIT or spec['gate_sha256'] != GATE_SHA or sha(gate) != GATE_SHA
            or spec['allow_gate_waiver'] != 'veh_stable' or spec['approved_by'] != 'user' or not spec['reason']
            or len(spec['stage3_commit']) != 40 or set(spec['changes']) != LAUNCH_FILES):
        raise RuntimeError('Invalid V5-C waiver or changed gate')
    original = read(gate)['release']
    tested = {k: original[k] for k in live}
    if live != {**tested, **spec['changes']}:
        raise RuntimeError('V5-C deployment differs from the approved source hashes')
    return tested


def cache_binding(cfg, *, coverage=False):
    """Verify the sealed full SHA256 scan, current manifests and SQLite index once at startup."""
    proof = read(CACHE/'verified.json')
    hashes = {str(CACHE/'verified.json'): sha(CACHE/'verified.json')}
    if hashes[str(CACHE/'verified.json')] != VERIFIED or proof['frames'] != sum(SPLITS.values()):
        raise ValueError('Wrong V5-B full-cache verification record')
    expected = {CACHE/'identity.json': proof['identity'], CACHE/'benchmark.json': proof['benchmark'],
                base.WORK/'stage3.json': proof['deploy']}
    for split in SPLITS:
        expected[CACHE/f'full_{split}.json'] = proof['manifests'][split]
    for file, digest in expected.items():
        if sha(file) != digest:
            raise ValueError(f'Changed V5-B manifest: {file}')
        hashes[str(file)] = digest
    identity = read(CACHE/'identity.json')
    actual = data_identity(cfg)
    if identity['teachers'] != cfg['teachers'] or any(identity[k] != v for k, v in actual.items()):
        raise ValueError('V5-B teacher, SQLite or split identity drift')
    hashes[cfg['index']] = actual['index']
    for split, digest in actual['manifests'].items():
        hashes[str(Path(cfg['manifests'])/f'{split}_manifest.json')] = digest
    if not coverage:
        return hashes

    seen = set()
    for split, n in SPLITS.items():
        info = read(CACHE/f'full_{split}.json')
        if (info['binding'] != proof['identity'] or info['deploy'] != proof['deploy']
                or len(info['records']) != n or not verify_proofs(info['devices'])):
            raise ValueError(f'Incomplete V5-B {split}')
        files = set()
        for row, r in zip(manifest(cfg['manifests'], split), info['records'], strict=True):
            token = row['token']
            if (r['index'] != row['index'] or r['token'] != token or token in seen
                    or not 0 < r['kept'] <= 3584 or len(r['sha256']) != 64):
                raise ValueError(f'Bad cache record {split}/{token}')
            files.add(frame_path(split, token))
            seen.add(token)
        if files != {p for d in (CACHE/split).iterdir() for p in d.iterdir()}:
            raise ValueError(f'Cache directory does not match {split} manifest')
    if len(seen) != 103288:
        raise ValueError('Wrong cache coverage')
    return hashes


def planner_type():
    base.planner_type()  # register the lightweight heads package without importing OpenMMLab
    from directe2e_heads.scene_latent_v5c_head import SceneLatentV5CHead
    return SceneLatentV5CHead


def audit(model):
    names = base.audit(model)
    if (sum(k.endswith('.SceneAttention') for k in names.values()) != 4
            or model.encoder.anchor_xyz.shape != (1, 456, 3)):
        raise ValueError('Expected two dense scene layers and 456 anchors')
    return names


def setup():
    # V5-B sets both TF32 switches, deterministic cuDNN and deterministic algorithms.
    device, proof = base.setup()
    proof.update(cudnn_deterministic=torch.backends.cudnn.deterministic,
                 capacity_gib=torch.cuda.get_device_properties(device).total_memory / 2**30)
    if not (proof['cudnn_deterministic'] and proof['deterministic'] and proof['tf32_matmul']
            and proof['tf32_cudnn'] and proof['capacity_gib'] > 85):
        raise RuntimeError('Incorrect precision or device capacity')
    return device, proof
