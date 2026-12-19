"""Common frame/candidate protocol and resumable, immutable SQLite publication."""
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import zlib

import numpy as np

from env.e2e.listwise_cache import identity, read, digest
from env.runtime import atomic_json
from .research_scene import STORE

V1 = 'nc dac ep ttc comfort ddc pdms'.split()
V2 = 'nc dac ddc tlc ep ttc lk hc ec epdms'.split()
HARD_COLS = 'weight distance longitudinal_m lateral_m heading_rad start_point_x start_point_y endpoint_x endpoint_y equal_child weighted_child combined group_score'.split()
TEXT = 'token log_name location reason violations previous_token parent paired_token'.split()
INT = 'time_us raw_index command density expert_valid selected original_selected oracle safe_count imitation_flip higher_road stage fallback group_id side'.split()
FLOAT = V2 + ['v1_'+k for k in V1[:-1]] + ['pdms'] + HARD_COLS + 'ade speed acceleration curvature turn road_pred oracle_pdms oracle_gap model_score'.split()
COLS = TEXT + INT + FLOAT
CAND = 'score road_pred col_pred hw_pred imitation ade'.split() + V1
VERSION = 1


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def key(value):
    require(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,99}', value), 'invalid id')
    return value


def path_for(run, split):
    return STORE / key(split) / (key(run)+'.sqlite')


def stat(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns]


class Evidence:
    def __init__(self):
        self.files = {}

    def add(self, path, sha=None, *, large=False):
        path = Path(path)
        name = str(path)
        if name not in self.files:
            stamp = stat(path)
            actual = None if large else digest(path)
            require(stamp == stat(path), f'changed while reading {path}')
            self.files[name] = [stamp, actual]
        if sha:
            require(self.files[name][1] == sha, f'SHA256 mismatch {path}')
        return self.files[name][1]

    def json(self, path, sha=None):
        self.add(path, sha)
        return read(path)

    def arrays(self, path, sha=None):
        self.add(path, sha)
        with np.load(path, allow_pickle=False) as data:
            return dict(data)


def verify(files, deep=False):
    def check(item):
        f, (stamp, sha) = item
        if stat(f) != stamp and sha and Path(f).parent == Path('configs/e2e'):
            # Historical snapshots pin the original bytes, independent of live training defaults.
            archived = STORE / 'sources' / sha / Path(f).name
            require(archived.is_file() and digest(archived) == sha, f'历史配置校验失败 {f}')
            return
        require(stat(f) == stamp and (not deep or not sha or digest(f) == sha), f'来源变化，需核查后重新导入 {f}')
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(check, files.items()))


def manifest(path):
    return read(path.with_suffix('.json'))


def unpack(data, fields):
    buf = memoryview(zlib.decompress(data))
    result, offset = {}, 0
    for name, dtype, shape in fields:
        size = int(np.prod(shape))
        values = np.frombuffer(buf, dtype, size, offset).reshape(shape)
        result[name] = values.tolist()
        offset += values.nbytes
    require(offset == len(buf), 'corrupt frame')
    return result


def create(db, fingerprint):
    cols = [k+' TEXT' for k in TEXT] + [k+' INTEGER' for k in INT] + [k+' REAL' for k in FLOAT]
    db.executescript(f"""
        CREATE TABLE build (id TEXT);
        CREATE TABLE scenes ({','.join(cols)}, trajectory BLOB, PRIMARY KEY(token));
        CREATE INDEX timeline ON scenes(log_name,stage,time_us);
        CREATE INDEX branches ON scenes(parent);
        CREATE TABLE details (id INTEGER PRIMARY KEY, context TEXT, data BLOB);
        CREATE TABLE candidates (frame INTEGER, candidate_idx INTEGER, {','.join(c+' REAL' for c in CAND)},
              PRIMARY KEY(frame,candidate_idx)) WITHOUT ROWID;
    """)
    db.execute('INSERT INTO build VALUES (?)', (fingerprint,))
    db.commit()


def derived(row, context, arrays, i):
    selected, pred = row['selected'], arrays['prediction'][i]
    ego = context['ego']
    length = np.linalg.norm(np.diff(pred[:, :2], axis=0, prepend=[[0,0]]), axis=1).sum()
    turn = float(np.unwrap(pred[:, 2])[-1])
    row.update({k:context[k] for k in ('raw_index','time_us','density','expert_valid','location')},
               speed=math.hypot(*ego[:2]), acceleration=math.hypot(*ego[2:4]),
               command=int(np.argmax(context['command'])), turn=turn,
               curvature=abs(turn)/length if length > .1 else None)
    if row.get('epdms') is not None:
        fields = V2[:4]
        violation_fields = fields + ['ttc','lk','hc','ec']
        prefix = ''
    else:
        prefix, fields, violation_fields = 'v1_', ['nc','dac','ddc'], V1[:-1]
    def failed(names, limit):
        return '+'.join(k.upper() for k in names if row.get(prefix+k) is not None and row[prefix+k] < limit)
    row.update(reason=failed(fields, 1e-12), violations=failed(violation_fields, 1))
    for k, dst in [('road_pred','road_pred'),('score','model_score'),('ade','ade')]:
        if k in arrays and row.get(dst) is None:
            row[dst] = float(arrays[k][i,selected])
    if 'pdms' in arrays:
        scores, road = arrays['pdms'][i], arrays['dac'][i]
        best = int(scores.argmax())
        row.update(oracle=best, oracle_pdms=float(scores[best]), oracle_gap=float(scores[best]-scores[selected]),
                   safe_count=int(((arrays['nc'][i]==1) & (road==1) & (arrays['ttc'][i]==1)).sum()))
        if 'road_pred' in arrays:
            higher = (road == 1) & (arrays['road_pred'][i] > row['road_pred'])
            row['higher_road'] = int(higher.any())
            if 'w_I' in arrays:
                score = arrays['score'][i]
                no_im = score - arrays['w_I'][i]
                row['imitation_flip'] = int((higher & (score <= score[selected]) & (no_im > no_im[selected])).any())


def publish(meta, rows, contexts, arrays, evidence, started):
    """Adapters supply aligned per-frame records and typed numeric tensors. No object arrays."""
    path = path_for(meta['run_id'], meta['split'])
    path.parent.mkdir(exist_ok=True, parents=True)
    n = len(rows)
    require(n and len(contexts)==n and len({r['token'] for r in rows})==n, 'duplicate/empty tokens')
    require(arrays['prediction'].shape == (n,8,3), 'prediction shape')
    k = arrays['candidates'].shape[1] if 'candidates' in arrays else 0
    if k:
        require(arrays['candidates'].shape == (n,k,8,3), 'candidate shape')
        ids = [r['selected'] for r in rows]
        require(all(0<=x<k for x in ids), 'selected index')
        np.testing.assert_array_equal(arrays['candidates'][np.arange(n),ids], arrays['prediction'])
        if all(c['expert_valid'] for c in contexts) and 'ade' not in arrays:
            gt = np.asarray([c['expert'] for c in contexts], dtype='f')
            arrays['ade'] = np.linalg.norm(arrays['candidates'][...,:2]-gt[:,None,:,:2], axis=-1).mean(-1)
    for name, data in arrays.items():
        require(len(data)==n and data.dtype.kind in 'fibu' and np.isfinite(data).all(), name)
        if name in CAND:
            require(data.shape==(n,k), name)
    fields = [(name, data.dtype.str, data.shape[1:]) for name,data in arrays.items()]
    meta.update(schema=VERSION, frames=n, candidate_count=k, fields=fields, dataset='NAVSIM',
                files=evidence.files, capabilities=list(arrays))
    fingerprint = identity(meta)
    meta['id'] = fingerprint
    tmp = path.with_suffix('.building')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and path.with_suffix('.json').is_file() and manifest(path)['id']==fingerprint:
            return manifest(path)
        db = sqlite3.connect(tmp)
        try:
            db.execute('PRAGMA cache_size=-64000')
            db.execute('PRAGMA temp_store=MEMORY')
            if db.execute("select 1 from sqlite_master where name='build'").fetchone():
                if db.execute('SELECT id FROM build').fetchone() != (fingerprint,):
                    db.close()
                    tmp.unlink()
                    db = sqlite3.connect(tmp)
                    create(db, fingerprint)
            else:
                create(db, fingerprint)
            done = db.execute('SELECT COUNT(*) FROM scenes').fetchone()[0]
            insert = 'INSERT INTO scenes VALUES ('+','.join(['?']*(len(COLS)+1))+')'
            add = 'INSERT INTO candidates VALUES ('+','.join(['?']*(len(CAND)+2))+')'
            for i in range(done, n):
                row, ctx = rows[i], contexts[i]
                require(row.get('time_us',ctx['time_us'])==ctx['time_us'], row['token'])
                derived(row,ctx,arrays,i)
                idx = db.execute(insert, [row.get(c) for c in COLS]+[arrays['prediction'][i].astype('<f4').tobytes()]).lastrowid
                blob = zlib.compress(b''.join(a[i].tobytes() for a in arrays.values()), 1)
                db.execute('INSERT INTO details VALUES (?,?,?)', (idx,json.dumps(ctx,allow_nan=False),blob))
                if k:
                    columns = [arrays[c][i].tolist() if c in arrays else [None]*k for c in CAND]
                    db.executemany(add, zip([idx]*k, range(k), *columns))
                if (i+1)%512 == 0:
                    db.commit()
            db.commit()
            require(db.execute('select count(*) from details').fetchone()[0]==n, 'incomplete')
            verify(meta['files'])
            meta['stats'] = dict(zip(('avg_epdms','zero_epdms','avg_pdms','zero_pdms'),db.execute(
                'select avg(epdms),sum(epdms=0),avg(pdms),sum(pdms=0) from scenes').fetchone()))
        finally:
            db.close()
        meta.update(seconds=round(time.monotonic()-started,3), bytes=tmp.stat().st_size)
        os.replace(tmp, path)
        atomic_json(path.with_suffix('.json'), meta)
        return meta
