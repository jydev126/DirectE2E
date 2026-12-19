"""Full post-training chain. Use the same selected EMA for all three splits."""
import os,sys,time,subprocess
from pathlib import Path
import numpy as np
from .recipes import config_path,config
from .io import read,save,sha,ROOT

def merge(root,tokens,ck):
    sel=np.empty(len(tokens),dtype=np.int64)
    poses=np.empty((len(tokens),8,3),'f')
    for rank in range(4):
        ids=np.arange(rank,len(tokens),4)
        path=root/f'rank_{rank}.npz'
        assert sha(path)==read(path.with_suffix('.json'))['sha256']
        with np.load(path) as part:
            assert part['checkpoint_sha256'].item()==ck
            np.testing.assert_array_equal(part['tokens'],tokens[ids])
            np.testing.assert_array_equal(part['index'],ids)
            np.testing.assert_array_equal(part['score'].argmax(-1),part['selected'])
            sel[ids],poses[ids]=part['selected'],part['poses']
    assert np.isfinite(poses).all()
    return sel,poses

def score(k,mode):
    from env.e2e import v4l_score as legacy
    cfg=config(k)
    legacy.ROOT=Path(cfg['eval_dir'])
    legacy.TRAIN=Path(cfg['work_dir'])/'train'
    legacy.METHOD=legacy.ROOT.name.removeprefix('navsim_')
    legacy.merge=merge
    ck=read(legacy.TRAIN/'best.json')['checkpoint_sha256']
    if mode=='navtest':
        legacy.navtest(ck)
    else:
        import score as hard_score
        globals()['Replay']=hard_score.Replay
        legacy.hard(mode,ck)

def oracle(root,tokens,pool,split):
    from concurrent.futures import ProcessPoolExecutor
    from env.e2e.v5b_val import all64_job,NAMES
    if split=='val':
        index=read('work_dirs/navsim/metric_cache_navtrain/token_index.json')
        records=[r for r in index['records'] if r['split']=='val']
        with np.load(root/'scores.npz') as ref: metrics=ref['metrics']
    else:
        from navsim.common.dataloader import MetricCacheLoader
        paths=MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
        records=[dict(token=t,path=str(paths[t]),sha256=sha(paths[t])) for t in tokens]
        with np.load(root/'predictions.npz') as ref: metrics=ref['metrics'][:,0]
    np.testing.assert_array_equal(tokens,[r['token'] for r in records])
    dst=root/'oracle'
    dst.mkdir(exist_ok=True)
    jobs=zip(records,pool['candidates'],strict=True)
    with ProcessPoolExecutor(max_workers=16) as workers:
        scores=np.asarray(list(workers.map(all64_job,jobs,chunksize=4)),dtype='f')
    ids=pool['selected']
    np.testing.assert_allclose(scores[np.arange(len(ids)),ids],metrics,rtol=0,atol=1e-6)
    np.savez(dst/'official.npz',tokens=tokens,selected=ids,metrics=scores,names=NAMES)
    save(dst/'official.json',dict(sha256=sha(dst/'official.npz'),binding=dict(
        shards=[sha(root/f'rank_{i}.npz') for i in range(4)])))
    return scores

def val_labels(cfg,pool):
    import torch
    from .data import V41Dataset,collate_labels
    from .losses import geometric_targets
    ds=V41Dataset(cfg,'val')
    np.testing.assert_array_equal(ds.tokens,pool['tokens'])
    values=[]
    for a in range(0,len(ds),16):
        ids=range(a,min(len(ds),a+16))
        labels=collate_labels([ds.labels(i,torch.from_numpy(ds.record(i)[2])) for i in ids])
        layer=dict(traj_20=torch.from_numpy(pool['traj_20'][ids]),traj_8=torch.from_numpy(pool['candidates'][ids]))
        values.append(geometric_targets(layer,labels,torch.from_numpy(pool['ego'][ids])).numpy())
    return np.concatenate(values).astype(np.int8)

def register(k,split):
    from env.evaluation import research_import as imp
    from env.evaluation.research_store import manifest,verify,path_for
    from env.evaluation.research_query import frame
    start=time.monotonic()
    cfg=config(k)
    best=read(Path(cfg['work_dir'])/'train/best.json')
    base=Path(cfg['eval_dir'])
    run=base.name.removeprefix('navsim_')
    root=base/({'val':f"epoch_{best['epoch']}",'navtest':'navtest','navhard':'navhard/full'}[split])
    imp.MODELS[run]=run
    imp.CONFIG[run]=config_path(k).stem.removeprefix('navsim_')
    imp.EPOCH[run]=best['epoch']
    imp.DEFAULT_MANIFEST=ROOT/'val_manifest.json'
    ev=imp.Evidence()
    info=[ev.json(root/f'rank_{i}.json') for i in range(4)]
    assert all(r['binding']['checkpoint']==best['checkpoint_sha256'] and r['binding']['config']==sha(config_path(k)) for r in info)
    reader=dict(val=imp.validation,navtest=imp.navtest,navhard=imp.navhard)[split]
    meta,rows,ctx,arrays=reader(ev,run,run,root)
    assert meta['epoch']==best['epoch'] and meta['checkpoint_sha256']==best['checkpoint_sha256']
    tokens=[r['token'] for r in rows]
    np.testing.assert_array_equal(arrays['score'].argmax(-1),[r['selected'] for r in rows])
    pool=imp.shards(ev,root,tokens)
    arrays['traj_20']=pool['traj_20']
    if k=='p':
        meta['weights']['progress']=cfg['inference']['w_prog']
        arrays['z_prog']=pool['z_prog']
        arrays['w_progress']=-cfg['inference']['w_prog']*(1-pool['progress'])
    if split in ('val','navtest'):
        scores=oracle(root,tokens,pool,split)
        ev.add(root/'oracle/official.npz',ev.json(root/'oracle/official.json')['sha256'])
        imp.attach_v1(rows,None,arrays,scores)
    if split=='val':
        arrays['y']=val_labels(cfg,pool)
    else:
        stamp=ev.json(root/'geometry.json')
        data=imp.align(ev.arrays(root/'geometry.npz',stamp['sha256']),tokens)
        arrays.update({n:a for n,a in data.items() if n!='tokens'})
        if split=='navhard':
            assert (arrays['y'][~arrays['gt_available']]==-1).all()
    meta.update(visual_shards=info,gt_release=ev.add(ROOT/'release.json',cfg['gt_release']))
    published=imp.publish(meta,rows,ctx,arrays,ev,start)
    path=path_for(run,split)
    assert published['id']==manifest(path)['id']
    verify(published['files'])
    for i in (0,len(tokens)//2,-1):
        assert frame(run,split,tokens[i])
    save(root/'registered.json',dict(id=published['id'],frames=len(tokens),index=str(path),checked=3))

def training_artifacts(cfg,best):
    import json
    from torch.utils.tensorboard import SummaryWriter
    out=Path(cfg['work_dir'])/'train'
    last=read(out/'last.json')
    curve=last['curve']
    reason='two_val_drops' if curve[-3]['pdms']>curve[-2]['pdms']>curve[-1]['pdms'] else 'epoch_limit'
    if reason=='two_val_drops':
        save(out/'early_stop.json',dict(epoch=last['epoch'],scores=[r['pdms'] for r in curve[-3:]]))
    save(out/'completed.json',dict(last,reason=reason,best=best,sha256=best['checkpoint_sha256'],
                                  last_sha256=last['checkpoint_sha256'],updates=last['epoch']*2660))
    with SummaryWriter(str(out/'tb')) as writer:
        with (out/'iterations.jsonl').open() as log:
            for line in log:
                row=json.loads(line)
                if row['step']%20: continue
                for name in ('total','rec','road','veh','smooth','scorer','progress','depth','grad','lr'):
                    if name in row: writer.add_scalar('train/'+name,row[name],row['step'])
        for row in curve: writer.add_scalar('val/PDMS',row['pdms'],row['step'])

def main(group,k):
    from .export import winner
    cfg,best,_=winner(k)
    training_artifacts(cfg,best)
    base=Path(cfg['eval_dir'])
    runner=['bash','env/e2e/v4_1/run.sh']
    def call(*args,mode=''):
        print('post',time.ctime(),*args,flush=True)
        subprocess.run([*runner,*args],env=dict(os.environ,NAVSIM_SCORE_MODE=mode),check=True)
    def cpu(module,*args,mode=''):
        call('cpu','-m','env.e2e.'+module,*args,mode=mode)
    for stage in ('val','navtest','smoke','full'):
        env='hard' if stage in ('smoke','full') else ''
        call(group,'export',k,stage,mode=env)
        if stage!='val':
            cpu('v4_1.post','score',k,stage,mode=env)
        if stage=='navtest':
            dest=str(base/'navtest')
            common=['--cache','work_dirs/navsim/epdms_navtest/metric_cache','--out',dest]
            cpu('navsim_epdms',*common,'--predictions',dest+'/predictions.npz','--workers','16',mode='epdms')
            cpu('navsim_epdms_reference',*common,'--work',dest+'/reference',mode='epdms')
    for split in ('val','navtest','navhard'):
        if split!='val':
            path=base/('navhard/full' if split=='navhard' else split)
            if not (path/'geometry.json').exists():
                cpu('v4_1.replay',str(path),split)
        cpu('v4_1.post','register',k,split)
    save(base/'complete.json',dict(passed=True,best=best,splits=['val','navtest','navhard']))

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    if sys.argv[1]=='score': score(*sys.argv[2:])
    elif sys.argv[1]=='register': register(*sys.argv[2:])
    else: main(*sys.argv[1:])
