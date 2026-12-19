"""Shared read-only query engine. Run IDs resolve to immutable snapshots, never arbitrary paths."""
from contextlib import closing, contextmanager
import csv
import threading
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlencode

import numpy as np

from .research_scene import STORE, relative, describe
from .research_store import COLS, V2, key, manifest, path_for, require, unpack
from env.runtime import digest


@lru_cache(32)
def _meta(path, size, mtime):
    return manifest(path)


def metadata(path):
    stamp = path.with_suffix('.json').stat()
    return _meta(path, stamp.st_size, stamp.st_mtime_ns)


@lru_cache(32)
def projection(path, snapshot):
    # On PolarFS one scattered page fault per few frames can dominate a full query.
    # Publish a small, contiguous read model, keyed by the source fingerprint.
    cache = path.with_suffix('.frames')
    if cache.exists():
        with cache.open('rb') as f:
            if f.read(64)==snapshot.encode():
                return f.read()
    with closing(sqlite3.connect(uri(path),uri=True)) as src, closing(sqlite3.connect(':memory:')) as dst:
        require(src.execute('select id from build').fetchone()[0]==snapshot,'index changed')
        dst.execute(src.execute("select sql from sqlite_master where name='scenes'").fetchone()[0])
        dst.execute('create table build(id text)')
        dst.execute('insert into build values(?)',(snapshot,))
        insert = 'insert into scenes values ('+','.join(['?']*(len(COLS)+1))+')'
        dst.executemany(insert,src.execute('select * from scenes order by rowid'))
        dst.commit()
        result = dst.serialize()
    tmp = cache.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_bytes(snapshot.encode()+result)
    os.replace(tmp,cache)
    return result


def notes():
    if not STORE.exists():
        STORE.mkdir(exist_ok=True,parents=True)
    db = sqlite3.connect(STORE/'cases.sqlite',timeout=10)
    db.row_factory = sqlite3.Row
    if db.execute("pragma user_version").fetchone()[0]==1:
        return db
    db.executescript("""
    CREATE TABLE IF NOT EXISTS collections(name TEXT, snapshot TEXT, token TEXT, pos INT,
                                           PRIMARY KEY(name,snapshot,token)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS annotations(snapshot TEXT, token TEXT, tag TEXT, note TEXT,
                                           PRIMARY KEY(snapshot,token)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS diagnostics(snapshot TEXT, token TEXT, candidate_idx INT, method TEXT,
                                           fields TEXT, source TEXT, PRIMARY KEY(snapshot,token,candidate_idx,method)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS sources(sha TEXT PRIMARY KEY, path TEXT, metadata TEXT);
    PRAGMA user_version=1;
    """)
    return db


def public(meta):
    return {k:v for k,v in meta.items() if k not in ('files','fields')}


def catalog():
    with closing(notes()) as db:
        sets = [dict(r) for r in db.execute('select name,snapshot,count(*) n from collections group by name,snapshot')]
    return dict(runs=[public(metadata(p)) for p in sorted(STORE.glob('*/*.sqlite')) if p.with_suffix('.json').exists()],
                collections=sets)


def summary(sqlrows):
    stats = {'n':len(sqlrows)}
    for k in ['epdms','pdms','ade','oracle_gap','b_epdms','b_pdms']:
        values = [row[k] for row in sqlrows if row.get(k) is not None]
        if values:
            stats[k] = sum(values)/len(values)
            if k.endswith('pdms'):
                stats[k+'_zero'] = values.count(0)
    for k in ('nc','dac','ddc','tlc','ttc','ec'):
        values = [row[k] for row in sqlrows if row.get(k) is not None]
        if values:
            stats[k+'_fail'] = sum(x<1 for x in values)
    return stats


def uri(path):
    return path.absolute().as_uri()+'?mode=ro&immutable=1'


@contextmanager
def connect(run, split='navtest', compare=None, third=None, compact=False):
    p = path_for(run,split)
    meta = metadata(p)
    with closing(sqlite3.connect(":memory:" if compact else uri(p),uri=True)) as db:
        db.row_factory = sqlite3.Row
        for alias,name in [('main',run),('bdb',compare),('cdb',third)]:
            if not name:
                continue
            path = path_for(name,split)
            m = meta if alias=="main" else metadata(path)
            require(m['protocol']==meta['protocol'] and m['split']==split and m['run_id']==name,
                    'split 或协议身份不同，无法对齐')
            if alias!='main':
                db.execute(f'ATTACH ? AS {alias}',(':memory:' if compact else uri(path),))
            if compact:
                db.deserialize(projection(path,m['id']),name=alias)
            require(db.execute(f'select id from {alias}.build').fetchone()[0]==m['id'],'index changed, retry')
            db.execute(f'PRAGMA {alias}.mmap_size=2147483648')
        db.execute('PRAGMA temp_store=MEMORY')
        yield db,meta


def set_cases(run,split,name,tokens):
    require(0<len(name)<=100, 'invalid collection')
    with connect(run,split,compact=True) as (db,m):
        valid = {r[0] for r in db.execute('select token from scenes')}
    tokens = list(dict.fromkeys(tokens))
    require(tokens and set(tokens)<=valid, 'empty set or unknown token')
    with closing(notes()) as w, w:
        w.execute('delete from collections where name=? and snapshot=?',(name,m['id']))
        w.executemany('insert into collections values (?,?,?,?)',
                      [(name,m['id'],t,i) for i,t in enumerate(tokens)])


def annotate(run,split,token,tag='',note=''):
    with connect(run,split) as (db,m):
        require(db.execute('select 1 from scenes where token=?',(token,)).fetchone(),token)
    with closing(notes()) as w, w:
        w.execute('insert or replace into annotations values (?,?,?,?)',(m['id'],token,tag,note))


def import_fields(run,split,path,definitions=None):
    path = Path(path)
    sha = digest(path)
    def rows():
        if path.suffix=='.parquet':
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches():
                yield from batch.to_pylist()
        else:
            with path.open() as f:
                yield from csv.DictReader(f) if path.suffix=='.csv' else (json.loads(x) for x in f)
    with connect(run,split) as (db,m), closing(notes()) as w,w:
        known = {r['token']:r for r in db.execute('select token,log_name,time_us from scenes')}
        w.execute('insert or ignore into sources values (?,?,?)',(sha,str(path),json.dumps(definitions)))
        count = 0
        for item in rows():
            token = item['token']
            ref = known[token]
            require(item.get('snapshot',m['id'])==m['id'],'快照不匹配')
            for k in ('run_id','protocol','split'):
                require(item[k]==m[k],k)
            require(item.get('log_name',ref['log_name'])==ref['log_name'] and
                    int(item.get('time_us',item.get('timestamp',ref['time_us'])))==ref['time_us'],token)
            idx = int(item['candidate_idx']) if item.get('candidate_idx') not in (None,'') else -1
            require(-1<=idx<m['candidate_count'],idx)
            method = key(item['method'])
            fields = {k:v for k,v in item.items() if k not in
                      ('run_id','protocol','split','token','candidate_idx','method','log_name','time_us','timestamp')}
            if path.suffix=='.csv':
                for k,v in fields.items():
                    try:
                        fields[k] = json.loads(v)
                    except (TypeError,ValueError):
                        pass
            w.execute('insert or replace into diagnostics values (?,?,?,?,?,?)',
                      (m['id'],token,idx,method,json.dumps(fields,allow_nan=False),sha))
            count += 1
        require(digest(path)==sha,'file changed')
        return count


def distance(a,b):
    delta = (np.frombuffer(a,'<f4')-np.frombuffer(b,'<f4')).reshape(-1,3)
    return float(np.linalg.norm(delta[:,:2],axis=-1).mean())


def authorize(action, arg1, arg2, schema, trigger):
    if action==sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_READ and arg1 in ('scenes','candidates','diagnostics','collections','annotations'):
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_FUNCTION and arg2 in (
            'abs','round','min','max','avg','sum','count','length','like','glob','lower','upper','substr','instr',
            'coalesce','nullif','ifnull','json_extract','sqrt','distance','sample','row_number'):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def query(run,split='navtest',compare=None,third=None,where='',order='',limit=None,offset=0,stage=None,
          seed=None,dedupe=False,collection='',group='',save='',token='',top=None):
    started = time.perf_counter()
    with closing(notes()):
        pass
    with connect(run,split,compare,third,compact='candidates' not in where.lower()) as (db,m):
        db.execute('attach ? as cases',((STORE/'cases.sqlite').absolute().as_uri()+'?mode=ro',))
        db.execute('pragma query_only=on')
        db.create_function('distance',2,distance,deterministic=True)
        db.create_function('sample',1,lambda t:hashlib.sha256(f'{seed}/{t}'.encode()).hexdigest(),deterministic=True)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,2**20)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH,80)
        db.set_authorizer(authorize)
        deadline = time.perf_counter()+30
        db.set_progress_handler(lambda:time.perf_counter()>deadline,10000)
        params = {'snapshot':m['id'],'collection':collection}
        joins = ['left join annotations n on n.snapshot=:snapshot and n.token=a.token']
        columns = ['a.'+k for k in COLS]+['n.tag','n.note']
        constraints = []
        if stage:
            params['stage'] = int(stage)
            constraints.append('a.stage=:stage')
        if collection:
            joins.append('join collections s on s.snapshot=:snapshot and s.token=a.token and s.name=:collection')
        if compare or third:
            for alias,name in [('b',compare),('c',third)]:
                if name:
                    joins.append(f'join {alias}db.scenes {alias} on {alias}.token=a.token and {alias}.log_name=a.log_name '
                                 f'and {alias}.time_us=a.time_us and {alias}.stage is a.stage')
                    columns += [f'{alias}.{k} as {alias}_{k}' for k in V2+['reason','selected','pdms','weight','combined','road_pred']]
            if compare:
                columns.append('distance(a.trajectory,b.trajectory) as trajectory_delta')
        if where.strip():
            require(len(where)<=4096 and not re.search(r';|--|/\*|\b(union|intersect|except|pragma|attach|with|order|limit)\b',
                                                       where,re.I),'条件只支持单个 SQL 表达式')
            constraints.append('('+where+')')
        if seed is not None:
            sort = 'sample(a.token)'
        elif order:
            require(all(re.fullmatch(r'(?:[abc]\.)?\w+(?: +(asc|desc))?',s.strip(),re.I)
                        for s in order.split(',')),'无效排序字段')
            sort = order if ' ' in order or ',' in order else order+' DESC'
        else:
            sort = 's.pos' if collection else 'a.log_name,a.time_us'
        sql = 'SELECT '+','.join(columns)+' FROM scenes a '+' '.join(joins)+' WHERE '+(' AND '.join(constraints) or '1')
        try:
            result = [dict(r) for r in db.execute(sql+' ORDER BY '+sort+',a.token',params)]
        except sqlite3.Error as e:
            raise ValueError(str(e)) from e
    if dedupe:
        seen = set()
        result = [r for r in result if r['log_name'] not in seen and not seen.add(r['log_name'])]
    if top is not None:
        require(int(top)>0,'Top-K 必须为正整数')
        result = result[:int(top)]
    if save and result:
        set_cases(run,split,save,[r['token'] for r in result[:limit]])
    stats = summary(result)
    if group:
        require(group in COLS+['tag'],'invalid group')
        groups = {}
        for r in result:
            groups.setdefault(r[group],[]).append(r)
        result = [{group:k,**summary(v)} for k,v in groups.items()]
    offset = max(0,int(offset))
    if token and limit:
        pos = next((i for i,r in enumerate(result) if r.get('token')==token),None)
        if pos is not None:
            offset = pos//limit*limit
    return dict(rows=result[offset:offset+limit if limit else None],stats=stats,total=len(result),offset=offset,
                ms=round(1000*(time.perf_counter()-started),2),snapshot=m['id'])


def frame(run,split,token,context=None):
    with connect(run,split) as (db,m):
        row = db.execute('select rowid,* from scenes where token=?',(token,)).fetchone()
        require(row, '不在此实验中')
        log = row['log_name']
        if context and context!=token:
            require(row['stage']!=2,'合成后继无连续日志')
            from .research_scene import sensor_log
            _,lookup,_ = sensor_log(split,log)
            require(context in lookup, '非同一日志')
            other = db.execute('select rowid,* from scenes where token=? and log_name=?',(context,log)).fetchone()
            if not other:
                return dict(token=context,log_name=log,context=describe(split,log,context),unscored=True)
            token, row = context, other
        detail = db.execute('select * from details where id=?',(row['rowid'],)).fetchone()
        ctx = json.loads(detail['context'])
        arrays = unpack(detail['data'],m['fields'])
        if 'states' in arrays:
            arrays['tracked'] = relative(np.array(arrays['states'])[:,:3],ctx['pose']).tolist()
        if row['previous_token']:
            prev = db.execute('select s.trajectory,d.context from scenes s join details d on s.rowid=d.id '
                              'where token=?',(row['previous_token'],)).fetchone()
            if prev:
                x,y,h = json.loads(prev['context'])['pose']
                points = np.frombuffer(prev['trajectory'],'<f4').reshape(-1,3).astype(float)
                c,s = np.cos(h),np.sin(h)
                points[:,:2] = points[:,:2] @ [[c,s],[-s,c]] + [x,y]
                points[:,2] += h
                arrays['previous'] = relative(points,ctx['pose']).tolist()
        family = []
        if row['parent']:
            family = [dict(r) for r in db.execute('select '+','.join(COLS)+
                      ' from scenes where parent=? order by stage, weight desc',(row['parent'],))]
        adjacent = {}
        if row['stage']!=2:
            for direction,sign,order in [('prev','<','desc'),('next','>','asc')]:
                r = db.execute(f'select token,time_us from scenes where log_name=? and stage is ? and time_us {sign} ? '
                               f'order by time_us {order} limit 1',(log,row['stage'],row['time_us'])).fetchone()
                if r:
                    adjacent[direction] = dict(r)
        with closing(notes()) as w:
            extra = [dict(method=r['method'],idx=r['candidate_idx'],fields=json.loads(r['fields']),source=r['source'])
                     for r in w.execute('select * from diagnostics where snapshot=? and token=?',(m['id'],token))]
            note = w.execute('select tag,note from annotations where snapshot=? and token=?',(m['id'],token)).fetchone()
        return dict(token=token,log_name=log,context=ctx,meta=public(m),row={k:row[k] for k in COLS},
                    arrays=arrays,diagnostics=extra,family=family,adjacent=adjacent,annotation=dict(note or {}))


def link(**args):
    return 'http://127.0.0.1:'+os.getenv('EVALUATION_PORT','18761')+'/research?'+urlencode(
        {k:v for k,v in args.items() if v is not None and v!='' and v is not False})
