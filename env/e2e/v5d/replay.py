"""CPU replay tasks, restricted to the locked validation winner."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from env.e2e import v5b_val
from env.e2e.listwise_cache import digest, identity, immutable_json, read
from env.e2e.v5d.accept import (TRAIN, TEST, V1, NAMES, EQ, config, get_best, merge, write_arrays)


def test_oracle(lock):
    from env.e2e.navcart.oracle import simulate
    from navsim.common.dataloader import MetricCacheLoader
    frozen = read(TEST/'frozen.json')
    assert frozen['lock'] == lock and frozen['predictions_sha256'] == digest(TEST/'predictions.npz')
    with np.load(TEST/'predictions.npz') as f:
        tokens, sel, reference = f['tokens'], f['selected'][:, 0], f['metrics'][:, 0]
    pool = merge(TEST, tokens)
    EQ(sel, pool['selected'])
    poses = pool['candidates']
    assert poses.dtype == np.float32 and poses.shape == (12146, 64, 8, 3)
    paths = MetricCacheLoader(V1).metric_cache_paths
    assert set(paths) == set(tokens)
    dest = TEST/'oracle'
    dest.mkdir(exist_ok=True)
    binding = dict(lock=lock, source=digest(__file__), scorer=digest('env/navsim/eval_all64_pdms.py'),
                   simulation=digest('env/e2e/navcart/oracle.py'), frozen=digest(TEST/'frozen.json'),
                   shards=[digest(TEST/f'rank_{i}.npz') for i in range(4)])
    immutable_json(dest/'identity.json', binding)
    records, blocks = [], []
    scores = np.empty((len(tokens), 64, 7), np.float32)
    with ProcessPoolExecutor(max_workers=16) as executor:
        for start in range(0, len(tokens), 128):
            block = slice(start, start+128)
            jobs = [(str(t), str(paths[t]), p) for t, p in zip(tokens[block], poses[block], strict=True)]
            file = dest/f'block_{start}.npz'
            marker = file.with_suffix('.json')
            if marker.exists():
                proof = read(marker)
                assert proof['binding'] == identity(binding) and digest(file) == proof['sha256']
                assert proof['cache'] == [digest(path) for _, path, _ in jobs]
                with np.load(file) as saved:
                    EQ(saved['tokens'], tokens[block])
                    scores[block] = saved['metrics']
            else:
                checks, metrics, states = zip(*executor.map(simulate, jobs, chunksize=2))
                scores[block] = np.stack(metrics)
            end = start+len(scores[block])
            np.testing.assert_allclose(scores[np.arange(start, end), sel[block]], reference[block],
                                       atol=1e-6, rtol=0)
            if not marker.exists():
                sha = write_arrays(file, tokens=tokens[block], metrics=scores[block], states=np.stack(states))
                proof = dict(binding=identity(binding), sha256=sha, cache=list(checks))
                immutable_json(marker, proof)
            blocks.append(digest(marker))
            records.extend(dict(token=t, path=p, sha256=h)
                           for (t, p, _), h in zip(jobs, proof['cache'], strict=True))
            print('navtest all64', end, len(tokens), flush=True)
    chosen = scores[np.arange(len(tokens)), sel]
    assert get_best() == lock
    pdms = scores[..., -1]
    sha = write_arrays(dest/'official.npz', tokens=tokens, selected=sel, metrics=scores, names=NAMES,
                       oracle=pdms.argmax(1), oracle_gap=pdms.max(1)-chosen[:, -1])
    immutable_json(dest/'official.json', dict(sha256=sha, frames=len(tokens), candidate_precision='fp32',
                   selected_max_error=float(np.abs(chosen-reference).max()),
                   oracle_pdms=float(scores[..., -1].max(1).mean(dtype='d')),
                   selected_pdms=float(chosen[:, -1].mean(dtype='d')),
                   blocks=blocks, binding=dict(binding, cache=identity(records))))


if __name__ == '__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    lock = get_best()
    epoch = lock['epoch']
    action, = sys.argv[1:]
    if action == 'check':
        done = read(TRAIN/'completed.json')
        if done['reason'] == 'user_early_stop':
            from env.e2e.v5d.finish import inspect_stop
            if inspect_stop(done['stop'], config()) != done:
                raise ValueError('Training data changed after stop')
        elif (TRAIN.parent/'train.exit').read_text().strip() != '0':
            raise ValueError('Unsuccessful training')
        print(epoch)
    elif action == 'val':
        v5b_val.SCORE_WORKERS = 16
        v5b_val.oracle_epochs(config(), [epoch])
    elif action == 'navtest':
        test_oracle(lock)
    else:
        raise ValueError(action)
