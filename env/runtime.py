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
