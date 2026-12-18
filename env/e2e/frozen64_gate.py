"""Validate historical rows, raw components, pair mapping and recomputed EC."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import pandas as pd
from env.e2e import navsim_epdms as e
from env.e2e.frozen64_common import (a, N, I, OUT, META, SRC, models, save, read, eq,
                                     digest, identity, atomic_json, np, METRICS)


def finalize(i):
    return a.finalize(i)


def block(tokens):
    src = a.CACHE/'blocks'/(tokens[0]+'.json')
    x = read(src)
    assert x['binding']==plan['binding'] and list(x['records'])==tokens
    rows = x['records']
    ii = [a.index[t] for t in tokens]
    times = [r['time_us'] for r in rows.values()]
    eq([r['log'] for r in rows.values()],ds[0]['logs'][ii])
    a.all_times[ii] = times
    for j,d in enumerate(ds):
        p = d['root']/'scores'/(tokens[0]+'.npz')
        meta = read(p.with_suffix('.json'))
        assert digest(p)==meta['sha256'] and digest(src)==meta['cache_index']
        assert identity(d['protocol'])==meta['binding']
        with np.load(p) as f:
            eq(f['tokens'],tokens)
            eq(f['time_us'],times)
            a.all_raw[j,ii] = f['raw'][:,0]
            a.all_states[j,ii] = f['states'][:,0]
    return rows


if __name__=='__main__':
    e.cpu_only()
    a.e, a.cfg = e, e.official_config()
    plan = read(a.CACHE/'plan.json')
    meta = read(a.CACHE/'identity.json')
    complete = read(a.CACHE/'completed.json')
    assert identity(meta)==plan['binding']==complete['binding'] and e.upstream()==meta['navsim']
    ds = a.models = models()
    a.K = 1
    a.index = dict(zip(ds[0]['tokens'],I))
    assert set(a.index)==set(a.cfg.train_test_split.scene_filter.tokens)
    a.all_raw = np.empty((2,N,19))
    a.all_states = np.empty((2,N,41,11))
    a.all_times = np.zeros(N,'i8')
    manifest = dict(split='navtest',n=N,logs=136,metrics_v1=METRICS,metrics_v2=e.SHORT,
                    source=digest(SRC),metadata=digest(META),cache_v2=complete,models={})
    ref = np.load(META)
    print('read candidate tables')
    for j,d in enumerate(ds):
        root = d['root']
        old = a.V4/'epoch_8'
        lock = read((root if j else old)/'lock.json')
        config = 'configs/e2e/navsim_v5c_latent.json' if j else lock['config']
        ckpt = 'work_dirs/e2e/navsim_v5c_scratch/train/best.ckpt' if j else lock['checkpoint']
        assert digest(config)==lock['config' if j else 'config_sha256']
        assert digest(ckpt)==lock['sha256'] and lock['sha256'].startswith(('bf3a9bdd5114','cf489aa46e53')[j])
        assert manifest['metadata']==lock['metadata' if j else 'metadata_sha256']
        assert d['protocol']['source']==digest(e.__file__) and d['protocol']['cache']==plan['binding']
        eq(ref['tokens'],d['tokens'])
        eq(ref['log_names'],d['logs'])
        path = root/'predictions.npz' if j else old/'pdms.npz'
        if not j:
            assert digest(path)==read(old/'pdms.json')['sha256']
        with np.load(path) as f:
            eq(f['tokens'],d['tokens'])
            eq(f['selected'].reshape(N),d['sel'])
            err = abs(f['metrics']-d['metrics'][I,d['sel']]).max()
            assert err<1e-6
            fields = f['names'].tolist()
        p = root/'oracle/official.json' if j else a.OUT/'v4_official.json'
        manifest[d['name']] = dict(lock=lock,checkpoint=ckpt,config=config,protocol=d['protocol'],
            oracle=d['oracle_sha'],v1_binding=read(p)['binding'],winner_fields=fields,
            winner_max_error=float(err),winner='FP32',others=str(d['score'].dtype),ties=d['ties'][0],
            raw_argmax_changes=int((d['sel']!=d['score'].argmax(1)).sum()))
        print(d['name'],err,fields,d['ties'][0])
    records = {}
    with ThreadPoolExecutor(12) as pool:
        for rows in pool.map(block,[plan['probe'],*plan['blocks']]):
            records.update(rows)
    assert identity(records)==complete['files_sha256'] and a.all_times.min()>0
    print('reconstruct v2')
    with mp.get_context('fork').Pool(2) as pool:
        v = np.stack(pool.map(finalize,[0,1]))
    for j,d in enumerate(ds):
        rows = pd.read_csv(d['root']/(d['method']+'.csv'),dtype={'token':str,'previous_token':str},keep_default_na=False).set_index('token').loc[d['tokens']]
        eq(rows.log_name,d['logs'])
        eq(rows.start_us,a.all_times)
        eq(rows.selected,d['sel'])
        prev = np.array([a.index.get(t,-1) for t in rows.previous_token])
        rows['start_time']=rows.start_us*1e-6
        rows['frame_type']=e.SceneFrameType.ORIGINAL
        pairs=e.infer_start_adjacent_mapping(rows.reset_index())
        eq(prev,[a.index.get(pairs.get(t),-1) for t in d['tokens']])
        eq(d['metrics'][I,d['sel'],1],v[j,:,1])
        eq((v[j,:,-1]==0).sum(),[392,555][j])
        np.testing.assert_allclose([d['ref'].mean(),v[j,:,-1].mean()],[[.900395,.893201],[.887868,.875156]][j],atol=5e-7,rtol=0)
        manifest[d['name']].update(v1=d['metrics'][I,d['sel']].astype(float).mean(0).tolist(),v2=np.nanmean(v[j],0).tolist())
        print(d['name'],d['ref'].mean(),np.nanmean(v[j],0))
    save(OUT/'baseline.npz',tokens=ds[0]['tokens'],logs=ds[0]['logs'],previous=prev,time_us=a.all_times,
         raw=a.all_raw,states=a.all_states,v2=v)
    manifest['baseline']=digest(OUT/'baseline.npz')
    atomic_json(OUT/'manifest.json',manifest)
