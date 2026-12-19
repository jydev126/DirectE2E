"""CPU replay CLI and discovery of atomically completed scoring artifacts."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys
import time
import traceback

from env.runtime import atomic_json
from .research_import import (HARD, MODELS, PLATEAU, WORK, EVAL, Evidence, navhard, navtest,
                              v4_pdms, validation, publish)
from .research_export import QUEUE, load_export
from .research_query import catalog, import_fields, link, query, set_cases
from .research_store import STORE, manifest, path_for, read, require, stat, verify


def discover():
    for marker in QUEUE.glob('*/*.json'):
        yield marker.stem,marker.parent.name,load_export,(marker,),[marker]
    for model,slug in MODELS.items():
        root = EVAL/('navsim_'+slug)
        if model == 'v5d':
            from env.e2e.v5d.finish import admitted
            if not admitted(WORK/root.name/'train', root):
                continue
            curve = read(WORK/root.name/'train/completed.json')['curve']
        nav = root/'navtest'
        tests = sorted(nav.glob('epdms_epoch_*'))+[nav] if model=='v4' else [nav]
        registered = set()
        for folder in tests:
            if not (folder/'frozen.json').exists():
                continue
            ready = (folder/'verified.json').exists()
            marker = folder/('verified.json' if ready else 'frozen.json')
            frozen = read(folder/'frozen.json')
            for method in frozen['methods']:
                name = model
                if model=='v4b' and method!='default':
                    name = 'v4b-cal'
                if model=='v4':
                    epoch = frozen['input'][method]['lock']['epoch']
                    if epoch in registered:
                        continue
                    registered.add(epoch)
                    name = 'v4' if epoch==8 else f'v4-ep{epoch}'
                oracle = folder/'oracle/official.json'
                yield name,'navtest',navtest,(model,folder,method,ready),[marker]+([oracle] if oracle.exists() else [])
        if model=='v4':
            for marker in nav.glob('epoch_*/pdms.json'):
                epoch = int(marker.parent.name.split('_')[-1])
                if epoch not in registered:
                    yield 'v4' if epoch==8 else f'v4-ep{epoch}','navtest',v4_pdms,(marker.parent,),[marker]
        hard = HARD/'full/v4' if model=='v4' else root/'navhard/full'
        for method in (('default','calibrated') if model=='v4b' else (None,)):
            folder = hard/method if method else hard
            marker = folder/'passed.json'
            if marker.exists():
                yield model+('-cal' if method=='calibrated' else ''),'navhard',navhard,(model,folder,method),[marker]
        train = WORK/root.name/'train'
        val = train/'val' if model.startswith('v5') else root
        final = root/'official_summary.json' if model=='v4b' else train/'completed.json'
        if model=='v4l':
            final = nav/'frozen.json'
        best = None
        if final.exists() and model!='v4':
            record = read(train/'best.json') if model=='v4l' else read(final).get('best',{})
            best = record.get('epoch')
        for folder in sorted(val.glob('epoch_*')):
            marker = folder/('official.json' if model=='v4' else 'metrics.json')
            if not marker.exists() and model in ('v4','v4b'):
                marker = folder/'geometry.json'
            epoch = folder.name.split('_')[-1]
            if marker.exists() and epoch.isdigit():
                if model == 'v5d':
                    if not 1 <= int(epoch) <= len(curve):
                        continue
                    verified = curve[int(epoch)-1]
                    if verified != dict(epoch=int(epoch), step=int(epoch)*2660, **read(marker)):
                        continue
                name = 'v4' if model=='v4' and epoch=='8' else model+'-ep'+epoch
                oracle = root/folder.name/'official.json'
                markers = [marker]
                if model.startswith('v5') and oracle.exists():
                    markers.append(oracle)
                if best==int(epoch):
                    markers.append(final)
                yield name,'val',validation,(model,folder),markers
    for method in ('steep','plateau'):
        folder = PLATEAU/'navtest'
        if (folder/'verified.json').exists():
            yield 'v4b-'+method,'navtest',navtest,('v4b',folder,method),[folder/'verified.json']
        folder = PLATEAU/'navhard/full'/method
        if (folder/'passed.json').exists():
            yield 'v4b-'+method,'navhard',navhard,('v4b',folder,method),[folder/'passed.json']


def registration(item, force=False):
    run,split,loader,args,markers = item
    path = path_for(run,split)
    stamps = {str(p):stat(p) for p in markers}
    if not force and path.exists() and path.with_suffix('.json').exists():
        old = manifest(path)
        if all(old['files'].get(p,[None])[0]==s for p,s in stamps.items()):
            verify(old['files'])
            return old
    start = time.monotonic()
    ev = Evidence()
    for marker in markers:
        ev.add(marker)
    result = loader(ev,run,*args)
    return publish(*result,ev,start)


def scan(auto=False, run=None, split=None, force=False):
    """Old experiments are opt-in. New completion markers are picked up even after downtime."""
    STORE.mkdir(parents=True,exist_ok=True)
    policy = STORE/'auto.json'
    if not policy.exists():
        atomic_json(policy,dict(since_ns=time.time_ns(),val=False))
    cfg = read(policy)
    count = 0
    for item in discover():
        name,kind,_,_,markers = item
        if (run and name!=run) or (split and split!=kind):
            continue
        if auto:
            if (kind=='val' and item[2] is not load_export and not cfg['val']
                    and len(markers)==1 and markers[0].name!='official.json'):
                continue
            if item[2] is not load_export and max(p.stat().st_mtime_ns for p in markers)<cfg['since_ns']:
                continue
            p = path_for(name,kind)
            if p.exists() and p.with_suffix('.json').exists():
                old = manifest(p)
                if all(old['files'].get(str(f),[None])[0]==stat(f) for f in markers):
                    continue
        try:
            print('Registering',kind,name,flush=True)
            info = registration(item,force)
            print(json.dumps({k:info.get(k) for k in ('run_id','split','id','stats','seconds','bytes')}),flush=True)
            count += 1
        except Exception:
            if not auto:
                raise
            traceback.print_exc()
    if not auto:
        require(count,'无已完成的匹配实验，请用 discover 查看')


def export(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix=='.parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows),path)
    elif path.suffix=='.csv':
        with path.open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]) if rows else [])
            w.writeheader()
            w.writerows(rows)
    else:
        require(path.suffix=='.jsonl','expected .csv, .parquet or .jsonl')
        with path.open('w') as f:
            for r in rows:
                print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['discover','index','verify','scan','list','query','compare','fields','set'])
    parser.add_argument('--run','--a',dest='run')
    parser.add_argument('--b',dest='compare')
    parser.add_argument('--c',dest='third')
    parser.add_argument('--split')
    parser.add_argument('--where',default='')
    parser.add_argument('--order',default='')
    parser.add_argument('--stage',type=int,choices=[1,2])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--limit','--top',type=int)
    parser.add_argument('--group')
    parser.add_argument('--collection')
    parser.add_argument('--save')
    parser.add_argument('--file',type=Path)
    parser.add_argument('--definitions',type=Path)
    parser.add_argument('--export',type=Path)
    for opt in ('open','dedupe','force'):
        parser.add_argument('--'+opt,action='store_true')
    a = parser.parse_args()
    if a.mode=='discover':
        for name,kind,_,_,markers in discover():
            print(kind,name,*markers)
        return
    if a.mode=='list':
        for r in catalog()['runs']:
            print(r['split'],r['run_id'],r['frames'],statistics(r,r['stats']),r['protocol'])
        return
    if a.mode=='scan':
        STORE.mkdir(parents=True,exist_ok=True)
        with (STORE/'scan.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            scan(auto=True)
        return
    if not a.run:
        parser.error('--run or --a required')
    if a.mode=='compare' and not a.compare:
        parser.error('compare requires --b')
    if a.limit is not None and a.limit<1:
        parser.error('--limit must be positive')
    if a.mode in ('fields','set') and (not a.file or a.mode=='set' and not a.save):
        parser.error('fields requires --file, set requires --file and --save')
    if a.mode=='index':
        return scan(run=a.run,split=a.split,force=a.force)
    a.split = a.split or 'navtest'
    m = manifest(path_for(a.run,a.split))
    if a.mode=='verify':
        verify(m['files'],deep=True)
        print('OK',m['id'])
        return
    if a.mode=='fields':
        print(import_fields(a.run,a.split,a.file,read(a.definitions) if a.definitions else None))
        return
    if a.mode=='set':
        return set_cases(a.run,a.split,a.save,a.file.read_text().split())
    args = {k:getattr(a,k) for k in ('run','split','compare','third','where','order','stage','seed','limit',
                                      'dedupe','group','collection','save')}
    result = query(**args)
    print(json.dumps(statistics(m,dict(result['stats'],ms=result['ms']))),file=sys.stderr)
    if not a.group:
        enrich(result['rows'],m,a.compare,a.third)
    if a.export:
        export(a.export,result['rows'])
    if a.open and result['rows'] and not a.group:
        print(link(**{k:v for k,v in args.items() if k not in ('save','collection','limit')},
                   top=a.limit,collection=a.save or a.collection,token=result['rows'][0]['token']))
    elif not a.export:
        for r in result['rows'][:a.limit or 10]:
            print(json.dumps(r if a.group else {k:v for k,v in r.items() if v is not None},ensure_ascii=False))


def statistics(meta,stats):
    if meta['split']=='navhard':
        return dict(per_input=stats, full_run_two_stage_epdms=meta['summary']['combined']['EPDMS'])
    return stats


def enrich(rows,meta,compare=None,third=None):
    for row in rows:
        row.update(run_id=meta['run_id'],split=meta['split'],protocol=meta['protocol'],method=meta['method'],
                   compare=compare,third=third,
                   url=link(run=meta['run_id'],split=meta['split'],token=row['token'],compare=compare,third=third))


if __name__=='__main__':
    main()
