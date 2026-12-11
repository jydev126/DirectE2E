"""Shared model routing and immutable input identities for validation replay."""
import json
from pathlib import Path

from env.runtime import ROOT, digest

E2E_ARCHITECTURES = {'e2e_nuscenes_direct', 'e2e_nuscenes_direct_gtrs_scorer'}


def is_e2e_config(path):
    path = Path(path)
    if path.suffix != '.json':
        return False
    cfg = json.loads(path.read_text())
    if cfg.get('arch_version') not in E2E_ARCHITECTURES or cfg.get('dataset') != 'nuscenes':
        raise ValueError(f'不支持的 nuScenes 回放配置: {path}')
    return True


def e2e_weight_key(key):
    aliases = {'state_dict': 'ema', 'ema': 'ema', 'raw': 'model', 'model': 'model'}
    if key not in aliases:
        raise ValueError(f'不支持的 DirectE2E 权重类型: {key}')
    return aliases[key]


def validate_e2e_checkpoint(checkpoint, cfg, key):
    key = e2e_weight_key(key)
    if checkpoint.get('config') != cfg:
        raise ValueError('checkpoint 配置与所选配置不一致，请选择对应训练目录的权重')
    if key not in checkpoint:
        raise ValueError(f'checkpoint 缺少 {key} 权重')
    if key == 'ema' and not 0 < int(checkpoint.get('step', 0)) == int(checkpoint.get('ema_updates', -1)):
        raise ValueError('checkpoint EMA 更新数与训练步数不一致')
    return key


def replay_inputs(cache=None):
    """Bind inference and attribution caches to actual source, annotations and anchors."""
    sources = list((ROOT / 'mmdet3d').rglob('*.py'))
    sources.extend(ROOT / p for p in (
        'env/runtime.py', 'env/navsim/device_guard.py', 'env/e2e/nuscenes_data.py',
        'env/evaluation/replay_contract.py', 'env/evaluation/replay_inference.py',
        'env/evaluation/replay_attribution.py', 'env/evaluation/bev_attribution.py'))
    files = {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(sources))}
    for suffix in ('.record_index.npz', '.records'):
        p = ROOT / 'data/nuscenes' / ('bev-next-nuscenes_infos_val' + suffix)
        files[str(p.relative_to(ROOT))] = digest(p)
    if cache is not None:
        for name in ('anchors_64_disp.npy', 'val/tokens.json'):
            p = Path(cache).resolve() / name
            files[str(p)] = digest(p)
    return files
