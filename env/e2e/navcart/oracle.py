"""Native all-64 PDM simulations, resumable at 128-token blocks. Retain states."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from .watch import digest, load, dump
from env.e2e.v4b_stage2 import NAMES, write_arrays
from env.e2e.listwise_cache import identity, immutable_json
from env.navsim.eval_all64_pdms import _score_token_all64


def simulate(job):
    token,path,poses = job
    sha = digest(path)
    tok,metrics,states = _score_token_all64(job,return_states=True)
    assert tok==token and states.shape==(64,41,11) and metrics.shape==(64,7)
    assert np.isfinite(metrics).all() and np.isfinite(states).all()
    return sha,metrics,states


def main(root):
    from navsim.common.dataloader import MetricCacheLoader
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    frozen = load(root/'frozen.json')
    assert digest(root/'predictions.npz')==frozen['predictions_sha256']
    with np.load(root/'predictions.npz') as p:
        tokens,sel,selected = p['tokens'],p['selected'][:,0],p['metrics'][:,0]
        assert len(tokens)==12146 and set(tokens)==set(paths)
        assert all(Path(paths[t]).parents[2].name==log for t,log in zip(tokens,p['logs'],strict=True))
    pool = np.empty((len(tokens),64,8,3),'f')
    hashes = []
    for i in range(8):
        file = root/f'rank_{i}.npz'
        sha = digest(file)
        assert load(file.with_suffix('.json'))['sha256']==sha
        hashes.append(sha)
        with np.load(file) as z:
            assert z['checkpoint_sha256'].item()==frozen['checkpoint']
            np.testing.assert_array_equal(z['tokens'],tokens[i::8])
            np.testing.assert_array_equal(z['score'].argmax(1),sel[i::8])
            pool[i::8] = z['candidates']
    out = root/'oracle'
    out.mkdir(exist_ok=True)
    binding = dict(shards=hashes,source=digest(__file__),scorer=digest('env/navsim/eval_all64_pdms.py'),
                   frozen=digest(root/'frozen.json'),checkpoint=frozen['checkpoint'])
    immutable_json(out/'identity.json',binding)
    blocks,table,cache = [],[],[]
    with ProcessPoolExecutor(max_workers=24) as workers:
        for start in range(0,len(tokens),128):
            block = slice(start,start+128)
            jobs = [(t,str(paths[t]),a) for t,a in zip(tokens[block],pool[block],strict=True)]
            file = out/f'block_{start}.npz'
            marker = file.with_suffix('.json')
            if marker.exists():
                proof = load(marker)
                assert proof['binding']==identity(binding) and digest(file)==proof['sha256']
                assert [digest(p) for _,p,_ in jobs]==proof['cache']
                with np.load(file) as z:
                    np.testing.assert_array_equal(z['tokens'],tokens[block])
                    scores = z['metrics']
            else:
                checks,scores,states = zip(*workers.map(simulate,jobs,chunksize=2))
                scores = np.stack(scores)
                sha = write_arrays(file,tokens=tokens[block],metrics=scores,states=np.stack(states))
                proof = dict(binding=identity(binding),sha256=sha,cache=list(checks))
                dump(marker,proof)
            blocks.append(digest(marker))
            table.append(scores)
            cache.extend(dict(token=t,path=p,sha256=h) for (t,p,_),h in zip(jobs,proof['cache'],strict=True))
            print('all64',start+len(jobs))
    metrics = np.concatenate(table)
    rows = np.arange(len(sel))
    error = float(np.abs(metrics[rows,sel]-selected).max())
    assert error<1e-6
    values = metrics[:,:,-1].astype(float)
    upper,actual = float(values.max(1).mean()),float(values[rows,sel].mean())
    sha = write_arrays(out/'official.npz',tokens=tokens,selected=sel,metrics=metrics,names=NAMES,
                       oracle=values.argmax(1),oracle_gap=values.max(1)-values[rows,sel])
    dump(out/'official.json',dict(frames=len(sel),sha256=sha,binding=dict(binding,metric_cache=identity(cache)),
                                 blocks=blocks,selected_max_error=error,oracle_pdms=upper,selected_pdms=actual,
                                 gap_pp=100*(upper-actual),candidate_precision='fp32'))


if __name__=='__main__':
    main(Path(sys.argv[1]))
