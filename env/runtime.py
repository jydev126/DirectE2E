"""Shared paths, configuration loading and content-based run provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    return Path(path).expanduser().resolve()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def load_config(path, overrides=()):
    from mmcv import Config, DictAction
    cfg = Config.fromfile(str(path))
    if overrides:
        parser = argparse.ArgumentParser()
        parser.add_argument('--options', nargs='+', action=DictAction)
        cfg.merge_from_dict(parser.parse_args(['--options', *overrides]).options)
    return cfg


def configure_training_batch(cfg, world_size):
    """Resolve a hardware-independent global batch and its epoch schedule."""
    if 'global_batch_size' not in cfg:
        return  # Other upstream configs retain their explicit per-device batch.
    batch = cfg.global_batch_size
    if type(world_size) is not int or world_size <= 0:
        raise ValueError('world_size must be a positive integer')
    if type(batch) is not int or batch <= 0 or batch % world_size:
        raise ValueError('global_batch_size must be positive and divisible by the selected device count')
    per_device = batch // world_size
    selected = cfg.data.get('samples_per_gpu')
    if selected is not None and (type(selected) is not int or selected != per_device):
        raise ValueError('data.samples_per_gpu * device count must equal global_batch_size; '
                         'use data.samples_per_gpu=None for automatic allocation')

    old_steps = cfg.num_iters_per_epoch
    steps = cfg.num_train_samples // batch
    if steps < 1:
        raise ValueError('global_batch_size exceeds the training sample count')
    if steps != old_steps:
        # Preserve epoch boundaries when CLI overrides change the global batch.
        schedules = [(cfg.runner, 'max_iters'), (cfg.checkpoint_config, 'interval'),
                     (cfg.evaluation, 'interval')]
        schedules += [(hook, 'interval') for hook in cfg.get('custom_hooks', [])
                      if hook['type'] == 'MEGVIIEMAHook']
        if any(schedule[field] % old_steps for schedule, field in schedules):
            raise ValueError('Changing global_batch_size requires epoch-aligned iteration intervals')
        for schedule, field in schedules:
            schedule[field] = schedule[field] // old_steps * steps
        cfg.num_iters_per_epoch = steps
    cfg.data.samples_per_gpu = per_device


def code_identity():
    """Hash actual code, including dirty/untracked files; independent of Git HEAD."""
    files = {}
    for folder in ('mmdet3d', 'tools', 'env'):
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.sh', '.so') and '__pycache__' not in path.parts:
                files[str(path.relative_to(ROOT))] = digest(path)
    try:
        head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except subprocess.CalledProcessError:
        head = None
    return {'files': files, 'git_head_for_reference': head}


def bind_identity(folder, identity):
    """Refuse stale caches without rewriting their original provenance."""
    path = Path(folder) / 'provenance.json'
    if path.exists():
        if json.loads(path.read_text()).get('identity') != identity:
            raise ValueError(f'Configuration, code, data or checkpoint changed: use a new output directory: {folder}')
    else:
        if any(Path(folder).glob('rank*.jsonl')) or (Path(folder) / 'curve_summary.json').exists():
            raise ValueError(f'Unversioned outputs already exist; use a new directory: {folder}')
        atomic_json(path, {'identity': identity})


def snapshot_config(cfg, path):
    """Save the fully resolved config, including inherited values and CLI overrides."""
    cfg.dump(str(path))
    return digest(path)
