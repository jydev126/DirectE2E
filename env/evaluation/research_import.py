"""Adapters for the frozen NAVSIM experiments. No training or evaluation module imports."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np

from env.e2e.listwise_cache import identity, read
from .navsim_contract import DEFAULT_MANIFEST
from .research_scene import HARD, EVAL, describe, sensor_path
from .research_store import V1, V2, Evidence, publish, require

MODELS = dict(v4='v4_kinematic', v4a='v4a_bnfix_frozen', v4b='v4b_road_margin',
              v4l='v4l', v5c='v5c_scratch', v5d='v5d_surf_field')
CONFIG = dict(v4a='v4a_frozen', v5c='v5c_latent')
EPOCH = dict(v4=8, v4a=9, v4b=7, v5c=7)
WORK = Path('work_dirs/e2e')
B = EVAL/'navsim_v4b_road_margin'
PLATEAU = EVAL/'navsim_v4b_plateau'
V4 = EVAL/'navsim_v4_kinematic'
V5C = EVAL/'navsim_v5c_scratch'
EQ = np.testing.assert_array_equal


def align(data, tokens):
    # Build the permutation from token identity, never from rank/array order.
    index = {t:i for i,t in enumerate(data['tokens'].tolist())}
    require(len(index)==len(data['tokens'])==len(tokens) and set(index)==set(tokens), 'token coverage')
    order = [index[t] for t in tokens]
    return {k:v[order] if k not in ('names','methods') and v.ndim and len(v)==len(tokens) else v
            for k,v in data.items()}


def shards(ev, root, tokens, hashes=None):
    paths = sorted(root.glob('rank_*.npz')) or sorted((root/'inference').glob('r*_*.npz'))
    if not paths:
        return {}
    parts = []
    for p in paths:
        meta = p.with_suffix('.json')
        if not meta.exists() and p.name.startswith('rank_'):
            meta = root/p.name.replace('rank_', 'done_').replace('.npz','.json')
        sha = ev.json(meta).get('sha256') if meta.exists() else None
        data = ev.arrays(p, sha)
        if hashes:
            ev.add(p, hashes[int(p.stem.split('_')[1])])
        parts.append(data)
    return align({k:np.concatenate([part[k] for part in parts]) for k,v in parts[0].items()
                  if v.ndim and len(v)==len(parts[0]['tokens'])}, tokens)


def physical(pool, sel, arrays, params=None):
    if 'score' in pool:
        arrays['score'] = pool['score']
    if 'z_safe' not in pool:
        return
    raw, im = pool['z_safe'], pool['z_im'].astype(float)
    z = raw.astype(float)
    arrays.update(z_safe=raw, z_im=pool['z_im'])
    if params:
        z[...,0] = params['gamma']*(pool['road_M_hat'].astype(float)-params['m_offset'])
        arrays['mapped_logit'] = z[...,0]
    logs = -np.logaddexp(0.,-z)
    road, col, hw = np.moveaxis(logs,-1,0)
    if params and 'm_safe' in params:
        road = np.minimum(0., road + np.logaddexp(0., -params['gamma']*(params['m_safe']-params['m_offset'])))
    log_im = im - np.logaddexp.reduce(im, axis=1, keepdims=True)
    arrays.update(road_pred=np.exp(road), col_pred=np.exp(col), hw_pred=np.exp(hw), imitation=np.exp(log_im),
                  w_R=1.5*road, w_C=1.5*col, w_H=.5*hw, w_I=.1*log_im)
    total = sum(arrays['w_'+k] for k in 'RCHI')
    if 'jerk_norm' in pool:
        arrays['w_P'] = -.02*pool['jerk_norm'].astype(float)
    else:
        arrays['residual'] = arrays['score']-total
    if params:
        arrays['score'] = total+arrays['w_P']
        EQ(arrays['score'].argmax(1), sel)
    for k in ('z_control','controls','traj_40','road_m_hat','road_M_hat','progress','jerk_norm','y','fixed','log_im'):
        if k in pool:
            arrays[k] = pool[k]


def candidates(meta, pool, sel, pred, params=None):
    arrays = dict(prediction=pred)
    poses = pool.get('candidates',pool.get('poses64',pool.get('poses')))
    if poses is None or poses.ndim != 4:
        return arrays
    idx = (np.arange(len(sel)),sel)
    EQ(poses[idx], pred.astype(poses.dtype))
    meta.update(pool_id=identity([meta['split'],meta['model'],meta['checkpoint_sha256'],
                                  hashlib.sha256(poses.tobytes()).hexdigest()]),
                precision=str(poses.dtype), score_precision=str(pool['score'].dtype) if 'score' in pool else None,
                weights=dict(R=1.5,C=1.5,H=.5,I=.1,P=-.02,progress=0.), mapping=params)
    arrays['candidates'] = poses.astype(np.float32)
    arrays['candidates'][idx] = pred
    physical(pool,sel,arrays,params)
    return arrays


def attach_v1(rows, metrics, arrays, all_metrics=None):
    if all_metrics is not None:
        chosen = all_metrics[np.arange(len(rows)), [r['selected'] for r in rows]]
        if metrics is not None:
            np.testing.assert_allclose(chosen, metrics, atol=1e-6, rtol=0.)
        else:
            metrics = chosen
        arrays.update({k:all_metrics[...,j] for j,k in enumerate(V1)})
    if metrics is not None:
        require(metrics.shape==(len(rows),7) and np.isfinite(metrics).all(), 'v1 metrics')
        for r, values in zip(rows, metrics):
            r.update({'v1_'+k:float(x) for k,x in zip(V1[:-1],values)}, pdms=float(values[-1]))


def contexts(ev, split, rows, records=None):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['log_name']].append((i,r['token']))
    result = [None]*len(rows)
    def load(log):
        ev.add(sensor_path(split,log), large=True)
        for i,t in groups[log]:
            result[i] = describe(split, log, t, records[t] if records else None)
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(load,groups))
    return result


def metadata(ev, run, model, split, method, epoch, sha, cfg_sha=None, code=None):
    cfg = Path('configs/e2e')/('navsim_'+CONFIG.get(model,MODELS[model])+'.json')
    meta = dict(run_id=run, model=model, split=split, method=method, epoch=epoch, weight='ema',
                checkpoint_sha256=sha, config=str(cfg), config_sha256=ev.add(cfg,cfg_sha), code=code)
    train = WORK/('navsim_'+MODELS[model])/'train'
    if sha:
        for name in ([f'epoch_{epoch}.pth',f'epoch_{epoch}.ckpt'] if epoch else [])+['best.ckpt','best.pth']:
            p = train/name
            if p.exists() and (not name.startswith('best') or model in ('v5c','v5d','v4l')):
                if name.startswith('best') and split=='val':
                    from env.runtime import digest
                    if digest(p)!=sha:
                        continue
                ev.add(p,sha)
                meta['checkpoint'] = str(p)
                break
    return meta


def csv_rows(ev, path, sha, field='token'):
    ev.add(path,sha)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {r[field]:r for r in rows}
    require(len(rows)==len(result), path)
    return result


def v2_values(src):
    out = {k:float(src[k.upper()]) if src[k.upper()] else None for k in V2}
    require(all((k=='ec' and v is None) or (v is not None and 0<=v<=1.0000001) for k,v in out.items()), src)
    return out


def frame_rows(tokens, logs, sel, original):
    return [dict(token=t, log_name=str(log), selected=int(s), original_selected=int(o))
            for t,log,s,o in zip(tokens,logs,sel,original,strict=True)]


def v2_test(ev, root, meta, rows, arrays, j):
    spec = ev.json(root/'protocol.json')
    verified = ev.json(root/'verified.json')
    require(identity(spec)==verified['binding'], 'EPDMS binding')
    ev.add(root/'predictions.npz',spec['predictions'])
    ev.add(root/'frozen.json',spec['frozen'])
    method = meta['method']
    require(spec['methods'][j]==method, 'EPDMS method')
    key = identity({k:spec[k] for k in ('cache','source')})
    meta.update(protocol='navtest-v2-'+key, metric_cache=spec['cache'], scorer=spec['source'])
    source = csv_rows(ev,root/(method+'.csv'),verified['results'][method]['sha256'])
    require(len(source)==len(rows)==verified['frames'], 'incomplete navtest')
    index = {r['token']:i for i,r in enumerate(rows)}
    for r in rows:
        s = source[r['token']]
        require(r['log_name']==s['log_name'] and int(s['selected'])==r['selected'] and s['valid']=='True'
                and abs(float(s['pdms_v1'])-r['pdms'])<1e-7, r['token'])
        r.update(v2_values(s), time_us=int(s['start_us']), previous_token=s['previous_token'] or None)
    states = np.full((len(rows),41,11), np.nan)
    raw = np.empty((len(rows),19))
    for p in sorted((root/'scores').glob('*.npz')):
        proof = ev.json(p.with_suffix('.json'))
        require(proof['binding']==verified['binding'],p)
        block = ev.arrays(p,proof['sha256'])
        ids = [index[t] for t in block['tokens']]
        require(np.isnan(states[ids]).all() and len(set(ids))==len(ids),p)
        EQ([rows[i]['time_us'] for i in ids],block['time_us'])
        states[ids],raw[ids] = block['states'][:,j],block['raw'][:,j]
    arrays.update(states=states, pre_aggregation=raw)


def selection(ev, method):
    cal = ev.json(B/'calibration.json')
    if method in ('steep','plateau'):
        lock = ev.json(PLATEAU/'lock.json')
        ev.add(B/'calibration.json',lock['calibration'])
        return cal,lock[method]
    return cal,cal[method] if method=='calibrated' else None


def v4_pdms(ev, run, root):
    info = ev.json(root/'pdms.json')
    lock = ev.json(root/'lock.json',info['lock'])
    d = ev.arrays(root/'pdms.npz',info['sha256'])
    epoch = lock['epoch']
    require(info['epoch']==epoch and info['frames']==len(d['tokens']),root)
    meta = metadata(ev,run,'v4','navtest',f'v4_epoch_{epoch}',epoch,lock['sha256'],lock['config_sha256'])
    meta.update(protocol='navtest-v1.1')
    tokens,sel = d['tokens'].tolist(),d['selected']
    pool = shards(ev,root,tokens)
    EQ(pool['selected'],sel)
    EQ(pool['log_names'],d['logs'])
    pred = pool['poses64'][np.arange(len(tokens)),sel]
    rows = frame_rows(tokens,d['logs'],sel,sel)
    arrays = candidates(meta,pool,sel,pred)
    attach_v1(rows,d['metrics'],arrays)
    return meta,rows,contexts(ev,'navtest',rows),arrays


def navtest(ev, run, model, root, method=None, v2=True):
    frozen = ev.json(root/'frozen.json')
    d = ev.arrays(root/'predictions.npz',frozen['predictions_sha256'])
    EQ(d['methods'],frozen['methods'])
    method = method or frozen['methods'][0]
    j = frozen['methods'].index(method)
    tokens, sel, pred = d['tokens'].tolist(), d['selected'][:,j], d['poses'][:,j]
    chk, cfg, params, epoch = frozen.get('checkpoint'),None,None,EPOCH.get(model)
    lock = frozen.get('lock',{})
    pool_root = root
    if model=='v4':
        lock = frozen['input'][method]['lock']
        epoch = lock['epoch']
        chk, cfg = lock['sha256'],lock['config_sha256']
        pool_root = V4/'navtest'/f'epoch_{epoch}'
        require(ev.json(pool_root/'lock.json')==lock, 'V4 lock')
    if model=='v5c':
        chk,cfg,epoch = lock['sha256'],lock['config'],lock['epoch']
    if model=='v5d':
        chk,epoch = lock['checkpoint'],lock['epoch']
    if model=='v4b':
        cal,params = selection(ev,method)
        chk,cfg = cal['best']['checkpoint_sha256'],cal['config_sha256']
        pool_root = B/'navtest'
        if 'calibration' in frozen:
            ev.add(B/'calibration.json',frozen['calibration'])
        else:
            ev.add(PLATEAU/'lock.json',frozen['lock'])
    if model=='v4l':
        epoch = ev.json(WORK/'navsim_v4l/train/best.json')['epoch']
    meta = metadata(ev,run,model,'navtest',method,epoch,chk,cfg,frozen.get('source') or
                    (lock.get('source') if isinstance(lock,dict) else None))
    pool = d if 'candidates' in d else shards(ev,pool_root,tokens)
    original = pool.get('selected',sel)
    if original.ndim==2:
        original = original[:,j]
    if not params:
        EQ(original,sel)
    rows = frame_rows(tokens,d['logs'],sel,original)
    for r,ade,pdms in zip(rows,d['ade'][:,j],d['pdms'][:,j]):
        r.update(ade=float(ade),pdms=float(pdms))
    arrays = candidates(meta,pool,sel,pred,params)
    metrics = d.get('metrics')
    if model=='v4':
        info = ev.json(pool_root/'pdms.json')
        data = align(ev.arrays(pool_root/'pdms.npz',info['sha256']),tokens)
        EQ(sel,data['selected'])
        metrics = data['metrics']
    if metrics is not None:
        metrics = metrics[:,j] if metrics.ndim==3 else metrics
        np.testing.assert_allclose(metrics[:,-1],d['pdms'][:,j],atol=1e-7)
    oracle = V5C/'navtest/road_audit/v4_official.npz' if model=='v4' and epoch==8 else root/'oracle/official.npz'
    all_scores = None
    if oracle.with_suffix('.json').exists():
        info = ev.json(oracle.with_suffix('.json'))
        binding = info['binding']
        if model=='v4':
            ev.add(pool_root/'pdms.npz',binding['pdms'])
            for i,sha in enumerate(binding['shards']):
                ev.add(pool_root/f'rank_{i}.npz',sha)
        elif 'lock' in binding:
            require(binding['lock']==lock,'oracle lock')
        data = align(ev.arrays(oracle,info['sha256']),tokens)
        EQ([x.lower() for x in data['names']],V1)
        EQ(data['selected'],sel)
        all_scores = data['metrics']
        meta['v1_cache'] = binding.get('cache',binding.get('metric_cache'))
    attach_v1(rows,metrics,arrays,all_scores)
    meta.update(protocol='navtest-v1.1')
    if v2:
        v2_test(ev,root,meta,rows,arrays,j)
    return meta,rows,contexts(ev,'navtest',rows),arrays


class Blocks(pickle.Unpickler):
    """Only for checksum-verified local pandas blocks, never HTTP or user imports."""
    def find_class(self, module, name):
        if module.startswith('navsim.') and name=='SceneFrameType':
            return str
        return super().find_class(module,name)


def hard_states(ev, root, passed, tokens):
    index = {t:i for i,t in enumerate(tokens)}
    states = np.full((len(tokens),41,11),np.nan)
    for p in sorted((root/'blocks').glob('*.pkl')):
        proof = ev.json(p.with_suffix('.json'))
        require(proof['binding']==passed['score_id'],p)
        ev.add(p,proof['sha256'])
        with p.open('rb') as f:
            df = Blocks(f).load()
        EQ(df.token.tolist(), proof['tokens'])
        ids = [index[t] for t in df.token]
        require(len(ids)==len(set(ids)) and np.isnan(states[ids]).all(),p)
        states[ids] = np.stack(df.ego_simulated_states)
    return states


def hard_rows(ev, root, passed, plan, d):
    hashes = passed['hashes']
    scores = csv_rows(ev,root/'tokens.csv',hashes['tokens.csv'])
    chains = csv_rows(ev,root/'chains.csv',hashes['chains.csv'],'parent')
    require(set(scores)==set(plan['records'])==set(d['tokens']) and len(scores)==passed['valid'],root)
    aligned = {}
    for i,(a,b,pairs) in enumerate(plan['groups']):
        group = (float(chains[a]['combined_EPDMS'])+float(chains[b]['combined_EPDMS']))/2
        for side,parent in enumerate([a,b]):
            chain = chains[parent]
            family = [p[side] for p in pairs]
            s = scores[parent]
            children = [scores[t] for t in family]
            equal = sum(float(r['EPDMS']) for r in children)/len(children)
            weighted = sum(float(r['weight'])*float(r['EPDMS']) for r in children)
            require(abs(weighted-float(chain['stage2_EPDMS']))<1e-10 and
                    abs(weighted*float(s['EPDMS'])-float(chain['combined_EPDMS']))<1e-10, parent)
            for t,other in [(parent,[b,a][side])]+[(p[side],p[1-side]) for p in pairs]:
                r,rec = scores[t],plan['records'][t]
                require((rec['parent'] or t)==r['parent']==parent and rec['log']==r['log_name']
                        and rec['stage']==int(r['stage']) and round(float(r['start_time'])*1e6)==rec['time_us'],t)
                pos = {k:float(r[k]) for k in ('weight','start_point_x','start_point_y','endpoint_x','endpoint_y',
                                                 'lateral_m','longitudinal_m','heading_rad')}
                if t!=parent:
                    pos['distance'] = math.hypot(pos['start_point_x']-float(s['endpoint_x']),
                                                 pos['start_point_y']-float(s['endpoint_y']))
                aligned[t] = dict(**v2_values(r),**pos,stage=rec['stage'],parent=parent,paired_token=other,
                                  group_id=i, side=side, time_us=rec['time_us'], fallback=int(chain['uniform_fallback']=='True'),
                                  equal_child=equal, weighted_child=weighted, combined=float(chain['combined_EPDMS']),
                                  group_score=group)
    require(abs(np.mean([aligned[a]['group_score'] for a,b,p in plan['groups']]) -
                passed['scores']['combined']['EPDMS'])<1e-10,'two-stage aggregation')
    return aligned


def replay_states(ev, binding, tokens, selected):
    """Plateau/steep reuse old state blocks for unchanged choices, plus sparse IDM reruns."""
    states = np.full((len(tokens),41,11),np.nan)
    for name,sha in binding['old'].items():
        root = B/'navhard/full'/name
        proof = ev.json(root/'passed.json',sha)
        d = align(ev.arrays(root/'predictions.npz',proof['hashes']['predictions.npz']),tokens)
        same = d['selected']==selected
        states[same] = hard_states(ev,root,proof,tokens)[same]
    missing = {(t,int(selected[i])):i for i,t in enumerate(tokens) if np.isnan(states[i]).any()}
    for marker in (PLATEAU/'navhard/replays').glob('*.json'):
        if not missing:
            break
        info = ev.json(marker)
        require(info['binding']==identity(binding),marker)
        pairs = [tuple(p) for p in info['batch']]
        if not missing.keys() & set(pairs):
            continue
        path = marker.with_suffix('.pkl')
        ev.add(path,info['sha256'])
        with path.open('rb') as f:
            df = Blocks(f).load()
        EQ(df.token.tolist(),[p[0] for p in pairs])
        for pair,state in zip(pairs,df.ego_simulated_states,strict=True):
            if pair in missing:
                states[missing.pop(pair)] = state
    require(not missing and np.isfinite(states).all(),'缺少重排后的 IDM 轨迹')
    return states


def navhard(ev, run, model, root, method=None):
    plan = ev.json(HARD/'preflight/plan.json')
    passed = ev.json(root/'passed.json')
    require(passed['passed'] and plan['binding']==identity(plan['source'])
            and identity(plan['records'])==plan['source']['records_sha256'],root)
    inf = ev.json(root/'inference_verified.json',passed['hashes']['inference_verified.json'])
    d = ev.arrays(root/'predictions.npz',passed['hashes']['predictions.npz'])
    require(passed['hashes']['predictions.npz']==inf['sha256'],root)
    tokens,sel = d['tokens'].tolist(),d['selected']
    reranked = method in ('steep','plateau')
    if reranked:
        binding = ev.json(PLATEAU/'navhard/binding.json')
        require(identity(binding)==inf['binding']==passed['binding'],root)
        ev.add(PLATEAU/'lock.json',binding['lock'])
        base = B/'navhard/full/default'
        base_proof = ev.json(base/'passed.json',binding['old']['default'])
        spec = ev.json(base/'score_identity.json')
        require(identity(spec)==base_proof['score_id'] and spec['cache']==binding['cache']
                and spec['source']==binding['scorer'] and spec['plan']==binding['plan'],root)
    else:
        spec = ev.json(root/'score_identity.json')
        require(identity(spec)==passed['score_id'] and spec['plan']==passed['binding']
                and spec['pred_sha256']==inf['sha256'],root)
    require(spec['plan']==plan['binding'] and spec['policy']=='reactive',root)
    ev.add(HARD/'protocol.py',spec['protocol'])
    ev.add(HARD/'score.py',spec['source'])
    protocol = identity({k:v for k,v in spec.items() if k not in ('model','pred_sha256')})
    sha, cfg, params, ep = inf.get('checkpoint'),None,None,EPOCH.get(model)
    if model=='v4':
        lock = ev.json(root/'inference/identity_0.json')
        require(lock['plan']==plan['binding'] and identity(lock)==inf['binding'],root)
        sha,cfg = lock['model']['sha256'],lock['model']['config_sha256']
    elif model=='v4b':
        cal,params = selection(ev,method)
        require((params if reranked else cal[method])==inf['params'] and cal['best']['checkpoint_sha256']==sha,root)
        cfg = cal['config_sha256']
    elif model in ('v4l','v5d'):
        ep = ev.json(WORK/('navsim_'+MODELS[model])/'train'/('best.json' if model=='v4l' else 'completed.json'))
        ep = ep.get('best',ep)['epoch']
    meta = metadata(ev,run,model,'navhard',method or passed['model'],ep,sha,cfg,inf.get('source'))
    meta.update(protocol='navhard-v2.2-idm-'+protocol,metric_cache=spec['cache'],summary=passed['scores'],
                scorer=spec['source'])
    pool = shards(ev,B/'navhard/full' if model=='v4b' else root,tokens)
    rows = frame_rows(tokens,[plan['records'][t]['log'] for t in tokens],sel,pool.get('selected',sel))
    scores = hard_rows(ev,root,passed,plan,d)
    for r in rows:
        r.update(scores[r['token']])
    arrays = candidates(meta,pool,sel,d['poses'],params)
    arrays['states'] = replay_states(ev,binding,tokens,sel) if reranked else hard_states(ev,root,passed,tokens)
    ctx = contexts(ev,'navhard',rows,plan['records'])
    audit = PLATEAU/'navhard/audit.npz'
    if model=='v4b' and audit.with_suffix('.json').exists():
        stamp = ev.json(audit.with_suffix('.json'))
        binding = ev.json(audit.parent/'binding.json')
        require(binding['plan']==spec['plan'] and binding['cache']==spec['cache'] and identity(binding)==stamp['binding'],audit)
        if not reranked:
            ev.add(root/'passed.json',binding['old'][method])
        data = ev.arrays(audit,stamp['sha256'])
        positions = {t:i for i,t in enumerate(tokens)}
        for j,t in enumerate(data['tokens']):
            i = positions[t]
            require(data[method][j]==sel[i],t)
            ctx[i]['idm_candidates'] = {name:col.tolist() for name,col in zip(data['names'],data['metrics'][j].T)}
        meta['idm_candidate_frames'] = len(data['tokens'])
    return meta,rows,ctx,arrays


def validation(ev, run, model, root):
    epoch = int(root.name.split('_')[-1])
    official = (root/'official.json').exists()
    geometry_only = not official and not (root/'metrics.json').exists()
    info = ev.json(root/('geometry.json' if geometry_only else 'official.json' if official else 'metrics.json'))
    spec = ev.json(DEFAULT_MANIFEST)
    tokens = [r['token'] for r in spec['records']]
    data = {} if geometry_only else align(ev.arrays(root/('official.npz' if official else 'scores.npz'),
                                                     info['sha256' if official else 'scores_sha256']),tokens)
    if (root/'candidates.npz').exists():
        pool = align(ev.arrays(root/'candidates.npz',info['candidates_sha256']),tokens)
    elif 'poses' in data and not (root/'rank_0.npz').exists():
        pool = data
    else:
        pool = shards(ev,root,tokens,info.get('candidates_sha256'))
    sel = pool['selected']
    if 'selected' in data:
        EQ(sel,data['selected'])
    pred = pool['poses']
    if pred.ndim==4:
        pred = pred[np.arange(len(sel)),sel]
    sha = info.get('checkpoint_sha256')
    train = WORK/('navsim_'+MODELS[model])/'train'
    if not sha and model.startswith('v5') and (train/'completed.json').exists():
        record = ev.json(train/'completed.json')
        if record['best']['epoch']==epoch:
            sha = record['sha256']
    meta = metadata(ev,run,model,'val','ema',epoch,sha)
    cache = Path('work_dirs/navsim/metric_cache_navtrain/token_index.json')
    if geometry_only:
        meta.update(protocol='val-geometry-'+ev.add(DEFAULT_MANIFEST),metric_cache=None)
    else:
        meta.update(protocol='val-v1.1-'+identity([ev.add(DEFAULT_MANIFEST),ev.add(cache)]),
                    metric_cache=ev.add(cache))
    rows = frame_rows(tokens,[r['log'] for r in spec['records']],sel,sel)
    if 'ade' in data and data['ade'].ndim==1:
        for row,ade in zip(rows,data['ade'],strict=True):
            row['ade'] = float(ade)
    arrays = candidates(meta,pool,sel,pred)
    if pool.get('ade') is not None and pool['ade'].ndim==2:
        arrays['ade'] = pool['ade']
    if official:
        attach_v1(rows,None,arrays,data['metrics'])
    elif not geometry_only:
        oracle = EVAL/('navsim_'+MODELS[model])/root.name/'official.json'
        all_scores = None
        if model.startswith('v5') and oracle.exists():
            proof = ev.json(oracle)
            record = proof['binding']['record']
            for k in ('scores_sha256','candidates_sha256'):
                require(record[k]==info[k],oracle)
            full = align(ev.arrays(oracle.with_suffix('.npz'),proof['sha256']),tokens)
            EQ(full['selected'],sel)
            EQ([x.lower() for x in full['names']],V1)
            all_scores = full['metrics']
        attach_v1(rows,data['metrics'],arrays,all_scores)
    ctx = contexts(ev,'val',rows)
    if sha:
        index = {t:i for i,t in enumerate(tokens)}
        for job in Path('eval_results/val_replay').glob('*/job.json'):
            old = read(job)
            if old.get('checkpoint_sha256')!=sha or old.get('weight_key')!='ema' or old.get('state')!='complete':
                continue
            for path in job.parent.glob('predictions/scene-*.json'):
                heat = job.parent/'attribution'/(path.stem+'.json.gz')
                if not heat.exists():
                    continue
                with gzip.open(heat,'rt') as f:
                    saved = json.load(f)
                require(saved['checkpoint']==sha and saved['model']==old['model'] and saved['weight_key']=='ema',heat)
                for p,h in zip(read(path),saved['frames'],strict=True):
                    i = index[p['token']]
                    if (h['token']==p['token'] and h['selectedIndex']==p['selected_index']==sel[i] and
                            np.allclose(p['conditions']['normal'],pred[i,:,:2],atol=.005,rtol=0)):
                        ctx[i]['attribution'] = f'/attribution/{job.parent.name}/{path.stem}'
                ev.add(heat)
                ev.add(path)
    meta['attribution_frames'] = sum('attribution' in c for c in ctx)
    return meta,rows,ctx,arrays


def validation_replay(job, scene):
    """Adapt a completed NAVSIM prediction shard to the shared, read-only replay UI."""
    from .navsim_contract import quality_names
    from .research_query import catalog, connect
    from .research_store import path_for, manifest
    from .research_traffic import VAL
    from urllib.parse import urlencode

    started = time.monotonic()
    ev = Evidence()
    task = read(job/'job.json')
    ident = ev.json(next(job.glob('identity-*.json')))
    require(task['dataset']==ident['dataset']=='NAVSIM' and task.get('scope') in (None,scene)
            and all(task[k]==ident[k] for k in ('model','weight_key','manifest_sha256'))
            and task.get('checkpoint_sha256',ident['checkpoint_sha256'])==ident['checkpoint_sha256'],
            '验证任务身份不一致')
    source = job/'predictions'/(scene+'.json')
    parts = ev.json(source)
    log = parts[0]['log']
    tokens = [p['token'] for p in parts]
    ids = np.array([p['selected_index'] for p in parts])
    poses = np.concatenate([np.asarray([p['proposals'] for p in parts]),
                            np.asarray([p['proposal_yaws'] for p in parts])[...,None]],axis=-1).astype('f')
    require(poses.shape[2:]==(8,3) and all(p['scene']==scene and p['log']==log and
            p['conditions']['normal']==p['proposals'][p['selected_index']] for p in parts),'验证帧不一致')
    pred = poses[np.arange(len(ids)),ids]
    run = 'job-'+job.name+'-'+scene
    sha = ident['checkpoint_sha256']
    def url(name):
        return '/research?'+urlencode(dict(run=name,split='val',token=tokens[0],where=f"a.log_name='{log}'"))
    path = path_for(run,'val')
    if path.is_file() and path.with_suffix('.json').is_file():
        old = manifest(path)
        if old['checkpoint_sha256']==sha and old['files'].get(str(source))==ev.files[str(source)]:
            return url(run)
    # Reuse the official scores only if the exact checkpoint, selection and poses match.
    for m in catalog()['runs']:
        if (m['split']!='val' or m.get('legacy_job') or m.get('checkpoint_sha256')!=sha
                or m.get('weight')!=task['weight_key']):
            continue
        with connect(m['run_id'],'val') as (db,_):
            matches = {r['token']:(r['selected'],r['trajectory']) for r in db.execute(
                'select token,selected,trajectory from scenes where log_name=?',(log,))}
            if all(matches.get(t)==(int(idx),p.astype('<f4').tobytes()) for t,idx,p in zip(tokens,ids,pred)):
                return url(m['run_id'])
    validation = ev.json(DEFAULT_MANIFEST,ident['manifest_sha256'])
    expected = {r['token']:r['index'] for r in validation['records'] if r['log']==log}
    require(all(expected.get(p['token'])==p['index'] for p in parts),'验证集清单不一致')
    ctx = [describe('val',log,t) for t in tokens]
    heat = job/'attribution'/(scene+'.json.gz')
    for p,c in zip(parts,ctx):
        c['quality'] = dict(zip(quality_names(task['model']),p['quality_probs'],strict=True))
        if heat.exists():
            c['attribution'] = f'/attribution/{job.name}/{scene}'
    cache = ev.add(VAL)
    meta = dict(run_id=run,split='val',model=task['model'],method='验证推理',weight=task['weight_key'],
                checkpoint_sha256=sha,legacy_job=job.name,legacy_scene=scene,log=log,
                protocol='val-v1.1-'+identity([ident['manifest_sha256'],cache]),metric_cache=cache)
    publish(meta,frame_rows(tokens,[log]*len(parts),ids,ids),ctx,
            dict(prediction=pred,candidates=poses),ev,started)
    return url(run)
