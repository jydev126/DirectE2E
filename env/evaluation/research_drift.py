"""Navtest NC<1, deduplicated by token. CPU LiDAR background diagnostic only."""
import csv
import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from .research_scene import DATA, STORE, sensor_log


def collisions():
    rows = defaultdict(dict)
    for path in sorted((STORE/'navtest').glob('*.frames')):
        raw = path.read_bytes()
        meta = json.loads(path.with_suffix('.json').read_text())
        assert raw[:64].decode() == meta['id']
        db = sqlite3.connect(':memory:')
        db.deserialize(raw[64:])
        assert db.execute('select count(*) from scenes').fetchone()[0] == 12146
        for log, token, nc in db.execute('select log_name,token,nc from scenes where nc<1'):
            rows[log].setdefault(token, {})[path.stem] = nc
        db.close()
    return rows


def grids(row):
    raw = (DATA/'sensor_blobs/test'/row['lidar_path']).read_bytes()
    head, body = raw.split(b'DATA binary\n', 1)
    assert b'SIZE 4 4 4 1 1 1' in head
    xyz = np.frombuffer(body, dtype='3f4,3u1')['f0'].astype(float)
    x,y,z = xyz.T
    keep = (z>.3)&(z<12)&(abs(x)<62)&(abs(y)<62)&(x*x+y*y>16)
    xyz = xyz[keep]
    x,y,z = xyz.T
    keep = np.ones(len(x),bool)
    for u,v,_,length,width,_,yaw in row['anns']['gt_boxes']:
        if max(abs(u),abs(v))>75:
            continue
        c,s = np.cos(yaw),np.sin(yaw)
        keep &= (abs((x-u)*c+(y-v)*s)>length/2+.6)|(abs((y-v)*c-(x-u)*s)>width/2+.6)
    m = row['ego2global']
    return xyz[keep]@m[:3,:3].T + m[:3,3]


def layers(cloud, origin):
    p = cloud-origin
    return [np.histogram2d(*p[mask,:2].T,bins=1000,range=[[-50,50]]*2)[0].clip(0,1).astype('f')
            for mask in ((p[:,2]>.6)&(p[:,2]<2.5),(p[:,2]>=2.5)&(p[:,2]<10))]


def match(a,b):
    from scipy.signal import fftconvolve
    corr = fftconvolve(b,a[::-1,::-1],mode='full')[979:1020,979:1020]
    peak = np.array(np.unravel_index(corr.argmax(),corr.shape))-20
    return [*map(float,peak/10),round(float(corr.max())),round(float(corr[20,20]))]


def displacement(pair, threshold):
    a,b = np.array(pair)
    if min(a[2],b[2])<100 or np.linalg.norm(a[:2]-b[:2])>.35 or np.abs([a[:2],b[:2]]).max()>=2:
        return None
    if min(np.linalg.norm(a[:2]),np.linalg.norm(b[:2]))>=threshold and all(p[2]>=1.15*p[3] for p in pair):
        return (a[:2]+b[:2])/2
    return np.zeros(2)


def classify(series, threshold=.5):
    credible = 0
    large = []
    for pair in series:
        shift = displacement(pair,threshold)
        if shift is not None:
            credible += 1
            if shift.any():
                large.append(shift)
    if any(u@v>.8*np.linalg.norm(u)*np.linalg.norm(v) for i,u in enumerate(large) for v in large[:i]):
        return 'drift'
    return 'uncertain' if credible<2 else 'other'


def scan(item):
    log,tokens = item
    rows,lookup,_ = sensor_log('navtest',log)
    @lru_cache(16)
    def points(index):
        return grids(rows[index])
    for token in sorted(tokens,key=lookup.get):
        i = lookup[token]
        origin = rows[i]['ego2global'][:3,3]
        ref = layers(points(i),origin)
        series = []
        for j in (4,6,8):
            if i+j<len(rows) and abs(rows[i+j]['timestamp']-rows[i]['timestamp']-j*500000)<120000:
                series.append([match(a,b) for a,b in zip(ref,layers(points(i+j),origin))])
        yield dict(log=log,token=token,nc=tokens[token],series=series)


def main():
    groups = collisions()
    folder = STORE/'drift'
    folder.mkdir(exist_ok=True)
    print('tokens',sum(map(len,groups.values())),len(groups),flush=True)
    def process(item):
        log,tokens = item
        path = folder/(log+'.json')
        if path.exists() and {r['token'] for r in json.loads(path.read_text())}==set(tokens):
            return json.loads(path.read_text())
        records = list(scan(item))
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(records))
        tmp.replace(path)
        return records
    items = sorted(groups.items(), key=lambda x:'00fcad6d092c5e8e' not in x[1])
    with ThreadPoolExecutor(4) as pool:
        records = []
        for index,batch in enumerate(pool.map(process,items)):
            for row in batch:
                row['nc'] = groups[row['log']][row['token']]
                row['status'] = classify(row['series'])
                if row['token']=='00fcad6d092c5e8e':
                    print(row,flush=True)
            records.extend(batch)
            if index%10==0:
                print(index,len(records),flush=True)
    runs = sorted({k for r in records for k in r['nc']})
    with (folder/'frames.csv').open('w',encoding='utf-8-sig') as out:
        w = csv.writer(out)
        w.writerow(['token','log','status',*runs,*[str(t)+'s_'+band+'_'+k for t in (2,3,4)
                    for band in ('low','high') for k in ['dx_m','dy_m','peak','overlap0']],'replay'])
        for r in sorted(records,key=lambda r:(r['status'],r['log'])):
            assert len(r['series'])==3
            w.writerow([r['token'],r['log'],r['status'],*[r['nc'].get(k,'') for k in runs],
                        *[v for pair in r['series'] for band in pair for v in band],
                        'http://127.0.0.1:18761/research?run='+next(iter(r['nc']))+'&split=navtest&token='+r['token']])
    with (folder/'summary.csv').open('w') as out:
        writer = csv.writer(out)
        writer.writerow(['run','nc','total','uncertain','drift_0.4','drift_0.5','drift_0.7'])
        for run in ['union','v4+v4l']+sorted({k for r in records for k in r['nc']}):
            for nc in (0,.5,1):
                subset = [r for r in records if any((run=='union' or k in run.split('+')) and
                          (nc==1 or v==nc) for k,v in r['nc'].items())]
                line = [run,'<1' if nc==1 else nc,len(subset),sum(r['status']=='uncertain' for r in subset),
                        *[sum(classify(r['series'],t)=='drift' for r in subset) for t in (.4,.5,.7)]]
                print(*line)
                writer.writerow(line)


    return records

def corroborate(records):
    """Check low-speed vehicles against the independently estimated background translation."""
    folder = STORE/'drift'

    def vehicles(row, speed):
        m = row['ego2global']
        a = row['anns']
        return {k: b[:3]@m[:3,:3].T+m[:3,3]
                for k,b,v,n in zip(a['track_tokens'],a['gt_boxes'],a['gt_velocity_3d'],a['gt_names'])
                if str(n).lower() in ('vehicle','car') and np.linalg.norm(v[:2])<=speed}

    def check(r, rows, i):
        base = vehicles(rows[i],.2)
        matched = []
        for step,pair in zip((4,6,8),r['series']):
            shift = displacement(pair,.5)
            if shift is None or not shift.any():
                continue
            future = vehicles(rows[i+step],.5)
            common = base.keys() & future.keys()
            agreeing = [k for k in common if np.linalg.norm((future[k]-base[k])[:2]-shift)<=.35]
            matched.append((step/2,len(common),len(agreeing)))
        return matched

    with (folder/'vehicles.csv').open('w') as out:
        w = csv.writer(out)
        w.writerow(['token','at_least_two_vehicles','two_agree','time_count_agree','evidence'])
        groups = defaultdict(list)
        for r in records:
            if r['status']=='drift':
                groups[r['log']].append(r)
        for log,data in groups.items():
            rows,lookup,_ = sensor_log('navtest',log)
            for r in data:
                assert len(r['series'])==3
                evidence = check(r,rows,lookup[r['token']])
                count = sum(m>=2 for _,_,m in evidence)
                w.writerow([r['token'],int(any(n>=2 for _,n,_ in evidence)),int(count>0),count,json.dumps(evidence)])
                if r['token']=='00fcad6d092c5e8e':
                    print(evidence)


if __name__=='__main__':
    corroborate(main())
