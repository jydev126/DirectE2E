"""Read-only rendering endpoints. Only explicit case annotations and collections are writable."""
import gzip
import csv
import io
import json
from pathlib import Path
import subprocess
import traceback
import threading
import time
from urllib.parse import parse_qsl, urlsplit
from functools import lru_cache

from .research_query import annotate, catalog, connect, frame, metadata, projection, query
from .research_scene import geometric_events, geometry, image, render, STORE
from .research_store import manifest, path_for, require, stat

HERE = Path(__file__).parent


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
        if raw:
            obj = frame(run,split,token,raw)
            return row[0],obj['context']
        return row[0],json.loads(row[1])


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
    elif action=='events':
        obj = geometric_events(frame(args['run'],args['split'],args['token']),args['split'])
    elif action in ('frame','photo','map'):
        run,split,token = (args[k] for k in ('run','split','token'))
        raw = args.get('context')
        if action=='frame':
            obj = frame(run,split,token,raw)
            if args.get('sensors','1')=='1':
                obj['sensors'] = render(split,obj['log_name'],obj['token'],obj['context'])
        else:
            log,ctx = context(run,split,token,raw,tuple(stat(path_for(run,split))))
            if action=='photo':
                return handler.send(200,image(split,log,raw or token,ctx,args['camera']),'image/jpeg',cache=True)
            obj = geometry(ctx)
    else:
        return handler.send(404,{})
    payload = json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    encoding = 'gzip' if len(payload)>4096 and 'gzip' in handler.headers.get('Accept-Encoding','') else None
    return handler.send(200,gzip.compress(payload,2) if encoding else payload,
                        'application/json; charset=utf-8',encoding=encoding)
