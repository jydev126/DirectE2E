"""Bind the resolved visual architecture and preprocessing to NAVSIM weights."""
import hashlib
import json
from pathlib import Path

from mmcv import Config

from env.runtime import ROOT
from env.navsim.data import CAMERAS, HEIGHT, HISTORY, WIDTH


def visual_identity(path, arch_version=None):
    path = Path(path)
    config = Config.fromfile(str(path if path.is_absolute() else ROOT / path))
    names = ('img_backbone', 'img_neck', 'depth_net', 'forward_projection',
             'img_bev_encoder_backbone', 'img_bev_encoder_neck')
    resolved = dict(mean=config.normalize_cfg.mean, std=config.normalize_cfg.std,
                    input_size=config.model.forward_projection.input_size,
                    grid_config=config.grid_config,
                    modules={name: config.model[name] for name in names},
                    preprocessing=dict(cameras=CAMERAS, history=HISTORY,
                                       size=(HEIGHT, WIDTH), channel_order='RGB to BGR',
                                       rectification='pinhole width-fit top-crop INTER_LINEAR'))
    # Preserve v1 checkpoint identity; new architectures carry an explicit tag.
    version = config.get('arch_version', arch_version)
    if version is not None:
        resolved['arch_version'] = version
        if 'align_prev_bev' in config:
            resolved['align_prev_bev'] = config.align_prev_bev
    if tuple(resolved['input_size']) != (HEIGHT, WIDTH):
        raise ValueError('Visual input_size differs from shared train/Agent preprocessing')
    # Canonical JSON also converts ConfigDict/tuples into checkpoint-safe builtins.
    payload = json.dumps(resolved, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return json.loads(payload), hashlib.sha256(payload.encode()).hexdigest()


def validate_visual_checkpoint(checkpoint):
    resolved, digest = visual_identity(checkpoint['config']['visual_config'],
                                       checkpoint['config'].get('arch_version'))
    if checkpoint.get('visual_config_sha256') != digest or checkpoint.get('resolved_visual_config') != resolved:
        raise ValueError('visual_config_sha256 mismatch or missing resolved visual config; refusing preprocessing drift')
    if checkpoint['config'].get('arch_version', 'v1') != resolved.get('arch_version', 'v1'):
        raise ValueError('Checkpoint arch_version differs from resolved visual config')
    return resolved, digest
