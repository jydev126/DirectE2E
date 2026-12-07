"""Offline evaluation geometry, using tracked annotations and raw maps only."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from env.preprocess import build_nuscenes_mmp_cache as cache
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos


def main():
    os.chdir(cache.ROOT)
    root=cache.ROOT/'data/nuscenes';out=cache.ROOT/'work_dirs/fb_mmp/val_geometry'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise FileExistsError(out/'manifest.json')
    infos=IndexedSerializedInfos(str(root/'bev-next-nuscenes_infos_val.pkl'))
    assert len(infos)==6019
    cache.init_worker(root)
    sdf=np.memmap(out/'drivable_sdf.dat',mode='w+',dtype=np.float16,shape=(len(infos),288,288))
    obbs=np.zeros((len(infos),32,6,5),np.float32);valid=np.zeros((len(infos),32,6),bool)
    maps=np.zeros(len(infos),bool);tokens=[]
    for i,info in enumerate(infos):
        d,maps[i]=cache.raster(info);sdf[i]=d
        obbs[i],valid[i]=cache.future_boxes(info);tokens.append(info['token'])
        if i%100==0:print('val geometry',i,flush=True)
    sdf.flush()
    torch.save(dict(boxes=torch.from_numpy(obbs),valid_mask=torch.from_numpy(valid),has_map=torch.from_numpy(maps)),out/'future_obbs.pt')
    (out/'manifest.json').write_text(json.dumps(dict(frames=len(infos),tokens=tokens,complete=True,
                                                     empty_map_fraction=float((~maps).mean())),indent=2)+'\n')

if __name__=='__main__':main()
