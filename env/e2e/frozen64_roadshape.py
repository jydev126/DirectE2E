"""Isolate shape and sampling on the exact official vector map at matched 20-step poses."""
import multiprocessing as mp
import gc
import pickle
import lzma
from pathlib import Path
import pandas as pd
import shapely as sh
from env.e2e.frozen64_road import geom, world, events
from env.e2e.frozen64_common import OUT, WORK, np, read, eq, digest


def frame(i):
    r=records[z['token'][i]]
    assert digest(r['path'])==r['sha256']
    cache=pickle.loads(lzma.decompress(Path(r['path']).read_bytes()))
    area=cache.drivable_area_map
    ids=area.get_indices_of_map_type(geom.LAYERS)
    polygons=[area._geometries[k] for k in ids]
    ks=np.flatnonzero(pop[i])
    loc=tr[i,ks]
    xyz=world(loc,cache.ego_state)
    cc=geom.corners(xyz)
    corner_bad=geom.outside(polygons,cc)
    centers=geom.centers(xyz)
    union=sh.union_all([p if p.is_valid else sh.make_valid(p) for p in polygons])
    sh.prepare(union)
    pts=sh.points(centers.reshape(-1,2))
    margin=sh.distance(sh.boundary(union),pts)*np.where(sh.covers(union,pts),1.,-1.)-geom.R
    margin=margin.reshape(len(ks),20,4)
    times=np.arange(1,21)*.2
    geometry=events('circle20',centers,margin<0,times)
    geometry.update(events('corner20',cc,corner_bad,times))
    depth=margin.reshape(len(ks),-1)
    geometry['circle20_first_margin']=np.where(geometry['circle20'],np.nan,
        depth[np.arange(len(ks)),(depth<0).argmax(1)])
    steps=step[i,ks]
    outside=steps<0
    first=outside.argmax(1)
    point=xyz[np.arange(len(ks)),first]
    return pd.DataFrame(dict(frame=i,candidate_idx=ks,matched=matched[i,ks],uncovered=invalid[i,ks],
        y_replay=steps.min(1)>=0,margin_sdf=steps.min(1),margin_polygon=margin.min((1,2)),
        **geometry,
        sdf_t=np.where(outside.any(1),.2*(first+1),np.nan),
        sdf_x=np.where(outside.any(1),point[:,0],np.nan),sdf_y=np.where(outside.any(1),point[:,1],np.nan)))


if __name__=='__main__':
    geom.no_device()
    z=dict(np.load(OUT/'val.npz'))
    cfg=read('configs/e2e/navsim_v4_kinematic.json')
    records={r['token']:r for r in read(cfg['metric_index'])['records'] if r['split']=='val'}
    with np.load(WORK/'integration_tf32.npz') as data:
        tr,step,matched,invalid=[data[k] for k in ['traj20','steps','matched','invalid']]
        eq(data['flip'],(step.min(2)>=0)!=z['y'])
    pop=(z['y']!=z['DAC'])|(~z['DAC']&(z['baseline_selected'][:,None]==np.arange(64)))
    idx=np.flatnonzero(pop.any(1))
    print('shape',len(idx),pop.sum())
    frames=[frame(idx[0])]
    gc.collect()
    gc.freeze()
    with mp.get_context('fork').Pool(8) as pool:
        for i,f in enumerate(pool.imap(frame,idx[1:],chunksize=4)):
            frames.append(f)
            if i%500==0:
                print(i)
    table=pd.concat(frames)
    eq(table[['frame','candidate_idx']].values,np.stack(np.where(pop),1))
    table.to_csv(OUT/'val_shape.csv',index=False)
    print('done',len(table))
