"""Producer API. Call write_shard per rank, then finish on rank zero after scoring."""
import fcntl
import hashlib
from pathlib import Path
import os

import numpy as np

from .research_store import V2, key, read, require, digest
from env.runtime import atomic_json

QUEUE = Path('eval_results/replay_exports')


def write_shard(directory, rank, **arrays):
    """One immutable shard. Replays of identical work are allowed; conflicts fail closed."""
    root = Path(directory)
    root.mkdir(parents=True,exist_ok=True)
    target = root/f'part-{int(rank)}.npz'
    n = len(arrays['tokens'])
    require(n and all(len(a)==n and not np.asarray(a).dtype.hasobject for a in arrays.values()),'frame counts')
    with target.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.exists():
            with np.load(target) as old:
                require(set(old)==set(arrays), 'shard schema changed')
                for k,v in arrays.items():
                    np.testing.assert_array_equal(v,old[k],strict=True)
        else:
            tmp = target.with_suffix('.writing')
            with tmp.open('wb') as out:
                np.savez(out,**arrays)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp,target)
        return dict(path=str(target.resolve()),sha256=digest(target),frames=n)


def finish(parts, *, run_id, split, model, method, protocol, metric_cache, code, checkpoint,
           config, epoch, weight, frames, pool_id=None, definitions=None, queue=QUEUE):
    """Publish one checksummed completion marker. The service imports it asynchronously."""
    require(split in ('navtest','val') and frames==sum(p['frames'] for p in parts),'split/frames')
    paths = set()
    for p in parts:
        require(p['path'] not in paths and digest(p['path'])==p['sha256'],p['path'])
        paths.add(p['path'])
    spec = dict(run_id=key(run_id),split=split,model=model,method=method,metric_cache=metric_cache,code=code,
                protocol=protocol,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                config=str(config),config_sha256=digest(config),epoch=epoch,weight=weight,frames=frames,
                pool_id=pool_id,definitions=definitions or {},parts=parts)
    marker = Path(queue)/split/(run_id+'.json')
    marker.parent.mkdir(parents=True,exist_ok=True)
    with marker.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if marker.exists():
            require(read(marker)==spec, 'run_id already registered')
        else:
            atomic_json(marker,spec)
    return marker


def load_export(ev,run,marker):
    from .research_import import attach_v1, contexts, frame_rows
    meta = ev.json(marker)
    require(run==meta['run_id'] and marker.parent.name==meta['split'],marker)
    for k in ('checkpoint','config'):
        ev.add(meta[k],meta[k+'_sha256'])
    chunks = [ev.arrays(p['path'],p['sha256']) for p in meta.pop('parts')]
    require(all(set(c)==set(chunks[0]) for c in chunks),'shard fields')
    arrays = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    tokens,logs,sel = (arrays.pop(k) for k in ('tokens','logs','selected'))
    require(len(tokens)==len(set(tokens))==meta['frames'] and sel.dtype.kind in 'iu','invalid token/selection')
    rows = frame_rows(tokens.tolist(),logs,sel,arrays.pop('original_selected',sel))
    for k in V2+['pdms','ade']:
        col = arrays.pop('scene_'+k,None)
        if col is not None:
            for row,v in zip(rows,col,strict=True):
                row[k] = float(v) if np.isfinite(v) else None
    attach_v1(rows,arrays.pop('v1',None),arrays,arrays.pop('all_v1',None))
    if 'candidates' in arrays:
        fingerprint = hashlib.sha256(arrays['candidates'].tobytes()).hexdigest()
        meta['pool_sha256'] = fingerprint
        meta['pool_id'] = meta.get('pool_id') or fingerprint
    return meta,rows,contexts(ev,meta['split'],rows),arrays
