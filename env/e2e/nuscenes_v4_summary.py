"""Verify V4 exports and recompute the BEV-Planner prefix metrics in float64."""
import argparse
import json
from pathlib import Path

import numpy as np
from env.e2e.nuscenes_v4_inputs import digest


def read(path):
    return json.loads(path.read_text())


def summarize(root, inputs, shards=0, scorer='env/e2e/score_nuscenes_native.py'):
    lock = read(root/'identity.json')
    assert lock['val_sha256'] == digest(inputs/'val.npz')
    parts = []
    for i in range(4):
        meta = read(root/f'rank{i}.json')
        assert all(meta[k] == v for k,v in lock.items())
        assert meta['proof']['physical'] == 4+i
        assert set(meta['end_nodes']) == {f'/dev/alixpu_ppu{k}' for k in range(4,8)}
        path = root/f'rank{i}.npz'
        assert meta['sha256'] == digest(path)
        with np.load(path) as data:
            np.testing.assert_array_equal(data['index'], np.arange(i,6019,4))
            parts.append(dict(data))
    order = np.concatenate([p['index'] for p in parts]).argsort()
    d = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    with np.load(inputs/'val.npz') as truth:
        for k in ('scene','token','command','ego','offset','valid'):
            np.testing.assert_array_equal(d[k],truth[k])
        np.testing.assert_array_equal(d['target'][...,:2],truth['target'])
        late = truth['age_us'] < 0
    assert len(set(d['token'])) == 6019 and len(set(d['scene'])) == 150
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind == 'f')
    idx = np.arange(6019)
    sel = d['selected']
    np.testing.assert_array_equal(sel, d['score'].argmax(1))
    np.testing.assert_array_equal(sel, (d['fixed'] + .1*d['log_im']).argmax(1))
    np.testing.assert_array_equal(d['poses'][...,:2], d['layer2_traj'][idx,sel])
    raw = d['poses64'][:,:,:6].astype(float)
    lever = d['offset'][:,None,None,0].astype(float) + 1j*d['offset'][:,None,None,1]
    shift = lever * (np.exp(1j*raw[...,2])-1.)
    diff = np.abs(raw[...,:2] + np.stack([shift.real,shift.imag],-1) - d['layer2_traj'])
    assert diff.max() < 1e-5
    errs = np.linalg.norm(d['layer2_traj'].astype(float)-d['target'][:,None,:,:2],axis=-1)
    e = errs[idx,sel]
    full = d['valid'].all(1)
    counts = d['valid'].sum(1)
    assert [int((counts>=i).sum()) for i in (2,4,6)] == [5719,5419,5119]
    l2 = np.stack([e[:,:i].mean(1) for i in (2,4,6)],1)
    def group(mask):
        return dict(n=int(mask.sum()), l2_m=l2[mask].mean(0).tolist(), avg_l2_m=float(l2[mask].mean()))
    main = group(full)
    assert main['n'] == 5119
    result = dict(checkpoint_sha256=lock['checkpoint_sha256'], samples=len(idx), scenes=150,
                  complete=main, excluding_late_first_can=group(full & ~late), late_first_can=group(full & late),
                  max_transform_error_m=float(diff.max()), minADE_3s_m=float(errs[full].mean(-1).min(-1).mean()),
                  threshold_m=lock['config']['max_avg_l2_m'], below_threshold=main['avg_l2_m'] < lock['config']['max_avg_l2_m'])
    rows = dict(index=idx, token=d['token'], scene=d['scene'], valid=d['valid'], late_first_can=late,
                l2=l2, poses=d['poses'], target=d['target'], selected=sel)
    if shards:
        native = {k:np.full((6019,3),np.nan) for k in ('L2','CR','CCR')}
        for i in range(shards):
            records = [json.loads(line) for line in (root/f'native_available_rank{i}.jsonl').read_text().splitlines()]
            assert [r['index'] for r in records] == idx[(idx%shards==i)&(counts>=2)].tolist()
            for r in records:
                j = r['index']
                assert d['token'][j] == r['token']
                for h in range(1,4):
                    for k in native:
                        if counts[j] >= h*2:
                            value = r[f'{k}_{h}']
                            assert np.isfinite(value) and (k == 'L2' or value in (0.,100.))
                            native[k][j,h-1] = value
        mask = np.isfinite(native['L2'])
        np.testing.assert_allclose(native['L2'][mask], l2[mask], rtol=1e-6, atol=1e-5)
        def stats(arr):
            means = np.nanmean(arr,0)
            return dict(horizons=means.tolist(), avg=float(means.mean()))
        result['native_complete'] = {k:stats(v[full]) for k,v in native.items()}
        result['native_available'] = {k:stats(v) for k,v in native.items()}
        result['native_counts'] = mask.sum(0).tolist()
        result['native_shards'] = shards
        result['native_scorer_sha256'] = digest(scorer)
        rows.update(native)
    rows['l2'][counts[:,None] < np.array([2,4,6])] = np.nan
    name = 'native_summary' if shards else 'summary'
    if shards:
        np.savez_compressed(root/'frames.npz', **rows)
    result['summary_source_sha256'] = digest(__file__)
    (root/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,allow_nan=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--native-shards',type=int,default=0)
    p.add_argument('--native-scorer',type=Path,default=Path('env/e2e/score_nuscenes_native.py'))
    a = p.parse_args()
    summarize(a.predictions,a.inputs,a.native_shards,a.native_scorer)
