"""Immutable identities and atomic, validated shards for frozen NAVSIM candidates."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

METRICS = ('NC', 'DAC', 'EP', 'TTC', 'Comfort', 'DDC', 'PDMS')
SUBSCORES = METRICS[:5]
SCHEMA = 1


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with part.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Identity drift: {path}')
    else:
        atomic_json(path, value)


def manifest(path, verify_sources=True):
    data = read(path)
    if data['schema'] != SCHEMA or identity(data['identity']) != data['identity_sha256']:
        raise ValueError('Manifest identity invalid')
    if data['split'] not in ('train', 'val', 'smoke'):
        raise ValueError('Stage 1 prohibits navtest')
    records = data['records']
    if len({r['token'] for r in records}) != len(records):
        raise ValueError('Duplicate tokens')
    expected = 'val' if data['split'] == 'smoke' else data['split']
    if any(r['split'] != expected for r in records):
        raise ValueError('Cross-split record')
    if verify_sources:
        for name, sha in data['identity']['files'].items():
            if digest(name) != sha:
                raise ValueError(f'Input/source drift: {name}')
        dataset_path = Path(data['identity']['metric_root']) / 'identity.json'
        dataset = read(dataset_path)
        if identity(dataset) != data['identity']['dataset_identity']:
            raise ValueError('Dataset identity drift')
        for name, sha in dataset['official_files'].items():
            if digest(name) != sha:
                raise ValueError(f'Official source/split drift: {name}')
    return data


def chunks(records, size):
    return [records[i:i + size] for i in range(0, len(records), size)]


def validate_arrays(arrays, tokens, scored=False):
    n = len(tokens)
    if arrays['tokens'].tolist() != list(tokens) or len(set(tokens)) != n:
        raise ValueError('Token/order mismatch')
    expected = {'poses64': (n, 64, 8, 3), 'target': (n, 8, 3), 'ade': (n, 64),
                'selected': (n,), 'native_score': (n, 64), 'ego_status': (n, 4), 'command': (n, 4)}
    if scored:
        expected['metrics'] = (n, 64, 7)
        if arrays['metric_names'].tolist() != list(METRICS):
            raise ValueError('Metric column order mismatch')
    for key, shape in expected.items():
        x = arrays[key]
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f'Invalid {key}: {x.shape}')
    if not np.issubdtype(arrays['selected'].dtype, np.integer):
        raise ValueError('Noninteger candidate index')
    if not np.array_equal(arrays['selected'], arrays['native_score'].argmax(-1)):
        raise ValueError('Native selection mismatch')
    ade = np.linalg.norm(arrays['poses64'][..., :2] - arrays['target'][:, None, :, :2], axis=-1).mean(-1)
    if not np.allclose(ade, arrays['ade'], rtol=0, atol=1e-5):
        raise ValueError('ADE mismatch')
    if scored and ((arrays['metrics'] < 0).any() or (arrays['metrics'] > 1).any()):
        raise ValueError('Metric range invalid')


def save_shard(path, arrays, binding, scored=False, **extra):
    path = Path(path)
    validate_arrays(arrays, arrays['tokens'].tolist(), scored)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with part.open('wb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)
    meta = dict(schema=SCHEMA, binding=binding, sha256=digest(path), samples=len(arrays['tokens']),
                tokens=arrays['tokens'].tolist(), scored=scored, **extra)
    atomic_json(path.with_suffix('.json'), meta)
    return meta


def load_shard(path, binding, tokens, scored=False):
    path = Path(path)
    if not path.exists() and not path.with_suffix('.json').exists():
        return None
    if not path.exists() or not path.with_suffix('.json').exists():
        # Uncommitted payload from an interrupted write is not a complete shard.
        return None
    meta = read(path.with_suffix('.json'))
    if meta['binding'] != binding or meta['sha256'] != digest(path) or meta['scored'] != scored:
        raise ValueError(f'Shard identity/corruption: {path}')
    if meta['tokens'] != list(tokens):
        raise ValueError('Shard metadata order mismatch')
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    validate_arrays(arrays, tokens, scored)
    return arrays


def binding(manifest_path, tf32=True, batch_size=2):
    return dict(manifest_sha256=digest(manifest_path), tf32=bool(tf32), batch_size=int(batch_size),
                deterministic_algorithms=True, schema=SCHEMA, metric_names=list(METRICS))
