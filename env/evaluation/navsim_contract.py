"""NAVSIM replay registration and the shared navtrain validation index."""
from collections import defaultdict
from pathlib import Path
import re

from env.e2e.listwise_cache import manifest, read
from env.runtime import digest

DEFAULT_MANIFEST = Path('work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/val_manifest.json')
DEFAULT_CACHE = Path('work_dirs/navsim/v2a/cache')
LOG = r'[0-9]{4}(?:\.[0-9]{2}){5}_veh-[0-9]+_[0-9]+_[0-9]+'
CAMERAS = ('CAM_L0', 'CAM_F0', 'CAM_R0', 'CAM_L1', 'CAM_R1', 'CAM_L2', 'CAM_B0', 'CAM_R2')
LISTWISE = 'navsim_depth_listwise_scorer.json'
PHYSICAL = ('navsim_v3_potential.json', 'navsim_v4_kinematic.json')
LABELS = {
    'bev_planner_v2a.json': 'V2-A · 历史对照',
    'navsim_base.json': 'Base · 无深度监督',
    'navsim_depth.json': 'Depth · 深度监督',
    LISTWISE: 'Depth 第 8 轮 EMA + Listwise v1',
    PHYSICAL[0]: 'V3-A · 物理势能',
    PHYSICAL[1]: 'V4 · 运动学控制',
}


def quality_names(model):
    if model in PHYSICAL:
        return ['road', 'col', 'hw']
    if model == LISTWISE:
        return ['NC', 'DAC', 'EP', 'TTC', 'Comfort']
    names = ['NC', 'DAC', 'TTC', 'EP', 'Comfort']
    return names if model == 'bev_planner_v2a.json' else names + ['DDC']


def validate_config(path):
    path = Path(path)
    cfg = read(path)
    if path.name not in LABELS:
        raise ValueError(f'未知 NAVSIM 配置 {path}')
    if path.name == LISTWISE:
        if cfg.get('subscore_order') != quality_names(path.name) or cfg.get('scorer_parameters') != 3665958:
            raise ValueError('需要 Listwise v1 配置')
    else:
        planner = dict(zip(PHYSICAL, ('V3-A', 'V4'))).get(path.name)
        if (cfg.get('arch_version') != 'v2a' or cfg.get('planner') != planner
                or Path(cfg['visual_config']).resolve() != path.resolve()
                or cfg.get('use_aux_heads', True) != (path.name == 'bev_planner_v2a.json')
                or (planner is None and cfg.get('num_quality', 5) != len(quality_names(path.name)))):
            raise ValueError(f'NAVSIM 回放配置不匹配 {path}')
    return cfg


def registration(path, directory):
    cfg = validate_config(path)
    done = read(directory / 'completed.json')
    epochs = cfg['epochs']
    listwise = path.name == LISTWISE
    if listwise:
        complete = done.get('stage') == 'train' and done.get('updates') == epochs * 2659
    else:
        complete = (done.get('epochs', done.get('epoch')) == epochs
                    and done.get('step', done.get('updates')) == done.get('ema_updates') == epochs * 2660)
    if not complete or not (directory / f'epoch_{epochs}.pth').is_file():
        raise ValueError(f'缺少 NAVSIM 完整训练记录或最终权重 {directory}')
    entries = {}
    for ep in range(epochs, 0, -1):
        weight = directory / f'epoch_{ep}.pth'
        if weight.is_file():
            entries[weight.name + '#ema'] = (weight, 'ema')
            entries[weight.name + '#raw'] = (weight, 'raw' if listwise else 'model')
    if listwise and (directory / 'best_ema.pth').is_file():
        entries['best_ema.pth#ema'] = (directory / 'best_ema.pth', 'ema')
    return LABELS[path.name], entries


def validate_checkpoint(cp, cfg, path, key, *, listwise=False):
    if cp.get('config') != cfg or key not in ('ema', 'raw' if listwise else 'model') or key not in cp:
        raise ValueError('NAVSIM checkpoint 的训练配置或权重类型不匹配')
    epoch = cp.get('epoch', 0)
    steps = epoch * (2659 if listwise else 2660)
    if (not 1 <= epoch <= cfg['epochs'] or cp.get('update' if listwise else 'step') != steps
            or cp.get('ema_updates') != steps):
        raise ValueError('NAVSIM 训练轮数、更新数与 EMA 不匹配')
    if path.name == 'best_ema.pth' and listwise and key == 'ema':
        if epoch != read(path.parent / 'best.json')['epoch']:
            raise ValueError('Listwise 最佳轮与训练记录不一致')
    elif path.name != f'epoch_{epoch}.pth':
        raise ValueError('NAVSIM 文件名与训练轮数不匹配')


def validation_logs(data):
    groups = defaultdict(list)
    records = data['records']
    if (data['split'] != 'val' or len(records) != 18179 or len({r['token'] for r in records}) != 18179):
        raise ValueError('需要 navtrain 完整 val 清单')
    for i, row in enumerate(records):
        if (row['split'] != 'val' or row['index'] != i or not re.fullmatch(LOG, row['log'])):
            raise ValueError(f'NAVSIM 验证清单错误 {i}')
        groups[row['log']].append(row)
    if len(groups) != 214:
        raise ValueError('NAVSIM 验证日志不完整')
    return {f'scene-{i:04d}': groups[name] for i, name in enumerate(sorted(groups), 1)}


def load_validation(path, expected=None):
    # No training or official metric caches are read for the normal replay.
    if expected and digest(path) != expected:
        raise ValueError('NAVSIM 验证清单发生变化')
    data = manifest(path, verify_sources=False)
    return data, validation_logs(data)
