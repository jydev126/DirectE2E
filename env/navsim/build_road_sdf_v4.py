"""Shared NAVSIM map helpers. The build command produces V4.1 geometry."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt
from navsim.common.dataclasses import Scene
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer

LAYERS = (Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA)
OFFSETS = np.array([-.480, .814, 2.108, 3.402], np.float32)
RADIUS = np.float32(1.318203797)
from env.e2e.v4_1.geometry import SHAPE, RESOLUTION, raster
SIZE = 256
MAPS = {}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    with tmp.open('wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False)+'\n').encode()))


def manifest(root, split):
    path = Path(root) / f'{split}_manifest.json'
    rows = read(path)['records']
    assert (len(rows), len({r['log'] for r in rows})) == {'val': (18179,214), 'train': (85109,978)}[split]
    assert len({r['token'] for r in rows}) == len(rows)
    assert all(r['split'] == split and r['index'] == i for i,r in enumerate(rows))
    return rows


def edt(mask):
    if not mask.any() or mask.all():
        return np.full(mask.shape, 50. if mask.all() else -50., np.float16)
    d = np.where(mask, distance_transform_edt(mask)-.5, .5-distance_transform_edt(~mask))*RESOLUTION
    assert np.isfinite(d).all()
    return d.clip(-50,50).astype(np.float16)


if __name__ == '__main__':
    import sys
    os.execvp('bash', ['bash','env/e2e/v4_1/cpu.sh','build',*sys.argv[1:]])
