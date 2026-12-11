"""Register existing navtrain metric caches for the official model-independent loader."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def immutable(path, payload):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing index differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name+'.part')
    with stage.open('wb') as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    os.replace(stage, path)


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifests', type=Path, nargs=2, required=True)
    p.add_argument('--audits', type=Path, nargs=2, required=True)
    p.add_argument('--delivery', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve(); dataset = read(root/'identity.json'); dataset_sha = identity(dataset)
    delivery = read(a.delivery)
    assert delivery['complete'] and delivery['total_frames'] == 103288
    records = []; counts = {}; tokens = set(); log_sets = []
    for split, n, mp, ap in zip(['train','val'], [85109,18179], a.manifests, a.audits, strict=True):
        m, audit = read(mp), read(ap)
        assert m['identity']['dataset_identity'] == dataset_sha
        assert audit['split'] == split and audit['passed'] and audit['covered'] == n
        assert digest(mp) == audit['manifest_sha256']
        assert digest(ap) == delivery['artifact_sha256'][str(ap)]
        assert len(m['records']) == len(audit['metric_cache_inputs']) == n
        logs = set()
        for row, scored in zip(m['records'], audit['metric_cache_inputs'], strict=True):
            token = row['token']; path = Path(scored['path'])
            assert token == scored['token'] and token not in tokens and path.is_absolute()
            assert str(path) == row['metric_cache'] and path.parent.name == token
            assert not any(c in str(path) for c in '\n\r,')
            assert scored['reused'] == row['reused_metric']
            if not scored['reused']:
                assert path.is_relative_to(root)
            records.append(dict(token=token, split=split, log=row['log'], path=str(path),
                sha256=scored['sha256'], readonly_reference=bool(scored['reused'])))
            tokens.add(token); logs.add(row['log'])
        counts[split] = n; log_sets.append(logs)
    assert not log_sets[0] & log_sets[1]
    metadata = root/'metadata'; csv_path = metadata/'metric_cache.csv'
    if metadata.exists() and any(p != csv_path for p in metadata.glob('*.csv')):
        raise ValueError('Official loader reads only its first CSV; ambiguous metadata directory')
    index = dict(schema=1, dataset_identity=dataset_sha, metric_file_name='metric_cache.pkl',
        counts=counts, model_independent=True, records=records)
    immutable(root/'token_index.json', encode(index))
    immutable(csv_path, ('file_name\n'+'\n'.join(r['path'] for r in records)+'\n').encode())
    from navsim.common.dataloader import MetricCacheLoader
    loader = MetricCacheLoader(root)
    assert loader.metric_cache_paths == {r['token']:r['path'] for r in records}
    samples = []
    for split, old in [('train',False),('val',False),('val',True)]:
        r = next(r for r in records if r['split']==split and r['readonly_reference']==old)
        cache = loader.get_from_token(r['token'])
        assert cache.ego_state is not None and cache.route_lane_ids
        samples.append(dict(token=r['token'], split=split, readonly_reference=old))
    result = dict(dataset_identity=dataset_sha, total=len(loader), counts=counts,
        new_files=sum(not r['readonly_reference'] for r in records),
        old_readonly_references=sum(r['readonly_reference'] for r in records),
        index_sha256=digest(root/'token_index.json'), official_csv_sha256=digest(csv_path),
        indexer_source_sha256=digest(__file__), official_loader_paths_exact=True,
        official_loader_deserialized_samples=samples, caches_moved_or_overwritten=0)
    immutable(root/'registration.json', encode(result))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
