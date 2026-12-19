"""Read-only rendering endpoints. Only explicit case annotations and collections are writable."""
import gzip
import csv
import io
import json
import select
from pathlib import Path
import subprocess
import traceback
import threading
import time
from urllib.parse import parse_qsl, urlsplit
from functools import lru_cache

from .research_query import annotate, catalog, connect, frame, metadata, projection, query
from .research_scene import geometric_events, view_map, image, preview, render, STORE, sensor_log
from .research_store import manifest, path_for, require, stat
from .research_traffic import cache_path

HERE = Path(__file__).parent


class TrafficWorker:
    """Serialize each devkit's CPU work. Keep the HTTP interpreter free of devkit imports."""
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None

    def get(self, run, split, token, snapshot):
        path = cache_path(snapshot,token)
        if path.is_file():
            return path.read_bytes()
        with self.lock:
            if not path.is_file():
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = subprocess.Popen(['bash',str(HERE/'research_traffic.sh'),split],
                                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
                p = self.proc
                p.stdin.write((json.dumps([run,split,token])+'\n').encode())
                while True:
                    if not select.select([p.stdout],[],[],420)[0]:
                        p.kill()
                        p.wait()
                        raise ValueError('交通回放超时')
                    line = p.stdout.readline()
                    require(line,'交通回放进程退出，请重试')
                    if line.startswith(b'TRAFFIC '):
                        info = json.loads(line[8:])
                        require('error' not in info,info.get('error'))
                        break
                require(path.is_file(),'实验快照已更新，请刷新')
            return path.read_bytes()


workers = {v:TrafficWorker() for v in ('v1','v2')}


def scan_loop():
    # Scoring scripts hash themselves. Observe completion records without changing those identities.
    while True:
        with (STORE/'registration.log').open('a') as log:
            subprocess.run(['bash','env/evaluation/research.sh','scan'], stdout=log,stderr=log)
        try:
            for path in STORE.glob('*/*.sqlite'):
                if path.with_suffix('.json').exists() and not path.with_suffix('.frames').exists():
                    projection(path, manifest(path)['id'])
        except Exception:
            traceback.print_exc()
        time.sleep(60)


def start():
    STORE.mkdir(parents=True,exist_ok=True)
    threading.Thread(target=scan_loop,daemon=True).start()


@lru_cache(64)
def context(run,split,token,raw,stamp):
    with connect(run,split) as (db,m):
        row = db.execute('select s.log_name,d.context from scenes s join details d on s.rowid=d.id '
                         'where token=?',(token,)).fetchone()
        require(row,'invalid token')
        ctx = json.loads(row[1])
        if raw and raw!=token:
            require(not ctx['scene_id'],'合成后继无连续日志')
            rows, lookup, poses = sensor_log(split,row[0])
            require(raw in lookup,'非同一日志')
            idx = lookup[raw]
            ctx = dict(time_us=int(rows[idx]['timestamp']),pose=poses[idx].tolist(),
                       location=rows[idx]['map_location'],scene_id=None,scene_sha256=None)
        return row[0],ctx


@lru_cache(128)
def frame_payload(run, split, token, raw, sensors, snapshot, notes_stamp):
    obj = frame(run,split,token,raw)
    require(obj.get('unscored') or obj['meta']['id']==snapshot, '实验已更新，请重新查询')
    if sensors:
        obj['sensors'] = render(split,obj['log_name'],obj['token'],obj['context'])
    data = json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    return gzip.compress(data,2)


def dispatch(handler,path,body=None):
    if path in ('/research','/research.js','/research.css'):
        suffix = path.split('.')[-1] if '.' in path else 'html'
        mime = dict(js='text/javascript',html='text/html',css='text/css')[suffix]
        return handler.send(200,(HERE/('research.'+suffix)).read_bytes(),mime+'; charset=utf-8')
    action = path.removeprefix('/api/research/')
    args = dict(parse_qsl(urlsplit(handler.path).query))
    if body is not None:
        if action=='note':
            annotate(**body)
            return handler.send(200,{'ok':True})
        if action!='save':
            return handler.send(404,{})
        args = body
    elif action in ('save','note'):
        return handler.send(405,{})
    if action=='runs':
        obj = catalog()
    elif action in ('query','save','export'):
        opts = {k:args[k] for k in ('run','split','compare','third','collection','where','order','stage','seed',
                                    'token','offset','top') if args.get(k)}
        opts.update(limit=min(100,max(1,int(args.get('limit',40)))),dedupe=args.get('dedupe') in ('1','True',True))
        if action=='save':
            opts.update(save=args['save'],limit=None)
        if action=='export':
            from .research import enrich
            opts.update(limit=None,offset=0)
            result = query(**opts)
            rows = result['rows']
            meta = metadata(path_for(opts['run'],opts['split']))
            require(result['snapshot']==meta['id'],'实验已更新，请重新查询')
            enrich(rows,meta,opts.get('compare'),opts.get('third'))
            stream = io.StringIO()
            if rows:
                writer = csv.writer(stream)
                writer.writerow(rows[0])
                for r in rows:
                    writer.writerow(["'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v
                                     for v in r.values()])
            return handler.send(200,stream.getvalue().encode('utf-8-sig'),'text/csv; charset=utf-8')
        obj = query(**opts)
        if action=='save':
            obj = dict(saved=obj['total'])
    elif action=='traffic':
        run,split,token = (args[k] for k in ('run','split','token'))
        m = metadata(path_for(run,split))
        require(split in ('val','navtest','navhard') and m['id']==args['snapshot'],'实验快照不匹配')
        payload = workers['v1' if split=='val' else 'v2'].get(run,split,token,m['id'])
        return handler.send(200,payload,'application/json; charset=utf-8',encoding='gzip')
    elif action=='events':
        obj = geometric_events(frame(args['run'],args['split'],args['token']),args['split'])
    elif action in ('frame','photo','preview','map'):
        run,split,token = (args[k] for k in ('run','split','token'))
        raw = args.get('context')
        if action=='frame':
            cases = STORE/'cases.sqlite'
            payload = frame_payload(run,split,token,raw,args.get('sensors','1')=='1',
                                    metadata(path_for(run,split))['id'],tuple(stat(cases)) if cases.exists() else ())
            compressed = 'gzip' in handler.headers.get('Accept-Encoding','')
            return handler.send(200,payload if compressed else gzip.decompress(payload),
                                'application/json; charset=utf-8',encoding='gzip' if compressed else None)
        else:
            log,ctx = context(run,split,token,raw,tuple(stat(path_for(run,split))))
            if action=='photo':
                return handler.send(200,image(split,log,raw or token,ctx,args['camera']),'image/jpeg',cache=True)
            if action=='preview':
                data = preview(split,log,raw or token,ctx['time_us'],ctx['scene_id'],ctx['scene_sha256'])
                return handler.send(200,data,'image/jpeg',cache=True)
            obj = view_map(ctx)
    else:
        return handler.send(404,{})
    payload = json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    encoding = 'gzip' if len(payload)>4096 and 'gzip' in handler.headers.get('Accept-Encoding','') else None
    return handler.send(200,gzip.compress(payload,2) if encoding else payload,
                        'application/json; charset=utf-8',encoding=encoding)
