"""Input×gradient and paired 5% deletion on the established 24 nuScenes frames."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from mmcv.parallel import collate, scatter
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from env.tests.mmp_gates import config, ROOT
sys.path.insert(0, str(ROOT/'env/evaluation'))
from bev_attribution import annotation_rows, sample, waypoint_attributions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--figures', required=True, type=Path)
    a=p.parse_args(); os.chdir(ROOT)
    torch.set_num_threads(4); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    cfg=config(); ds=build_dataset(dict(cfg.data.test, test_mode=True))
    chosen, examples, replay=sample(annotation_rows(ds), 6, False)
    assert len(chosen)==24
    model=build_model(cfg.model)
    cp=torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    assert cp.get('iter') == 10548 and cp.get('updates') == 21108
    model.load_state_dict(cp['state_dict'], strict=True); model.cuda().eval()
    a.out.mkdir(parents=True, exist_ok=True); a.figures.mkdir(parents=True, exist_ok=True)
    rows=[]
    for i in replay:
        data=scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            output=model.extract_img_bev_feat(data['img_inputs'], data['img_metas'])
        if i not in chosen: continue
        bev=output['img_bev_feat'][0].detach().requires_grad_(True)
        command=data['mmp_command']
        pred=model.planner_head(bev, command)['selected'][0]
        raw=waypoint_attributions(bev, pred).mean(1)
        clean=pred.detach().cpu().numpy()
        rng=np.random.default_rng(int(hashlib.sha256(ds.data_infos[i]['token'].encode()).hexdigest()[:16],16))
        count=int(np.ceil(.05*128*128))
        effects=[]
        for axis in range(2):
            heat=raw[axis].ravel()
            top=np.argsort(heat)[-count:]
            def delta(ids):
                modified=bev.detach().clone().flatten(2)
                modified[:,:,torch.as_tensor(ids.copy(), device=bev.device)]=0
                with torch.no_grad(): path=model.planner_head(modified.reshape_as(bev), command)['selected'][0].cpu().numpy()
                return float(np.linalg.norm(path-clean, axis=-1).mean())
            random=[delta(rng.choice(128*128,count,replace=False)) for _ in range(5)]
            effects.append(dict(raw_sum=float(heat.sum()), raw_q99=float(np.quantile(heat,.99)), raw_max=float(heat.max()),
                                top5_delta=delta(top), random5_delta=float(np.mean(random)), random_trials=random))
        np.savez_compressed(a.out/f'{i}.npz', raw=raw, pred=clean)
        rows.append(dict(index=i, token=ds.data_infos[i]['token'], scene=ds.data_infos[i]['scene_name'], axes=effects))
        print('attribution',len(rows),i,flush=True)
    assert len(rows)==24
    vmax=max(x['raw_q99'] for row in rows for x in row['axes'])
    if vmax == 0: vmax=1.
    for row in rows:
        raw=np.load(a.out/f"{row['index']}.npz")['raw']
        fig,ax=plt.subplots(1,3,figsize=(18,5))
        info=ds.data_infos[row['index']]
        front=Path(info['cams']['CAM_FRONT']['data_path'])
        ax[0].imshow(Image.open(front)); ax[0].set_title('Original CAM_FRONT'); ax[0].axis('off')
        for j in range(2):
            im=ax[j+1].imshow(raw[j],origin='lower',extent=(-16,48,-32,32),vmin=0,vmax=vmax,cmap='magma')
            ax[j+1].set(title=['x','y'][j],xlabel='x forward (m)',ylabel='y left (m)')
        fig.colorbar(im,ax=ax[1:].tolist(),label='Input × gradient magnitude')
        fig.savefig(a.figures/f"{row['index']}.png",dpi=120,bbox_inches='tight');plt.close(fig)
    (a.out/'summary.json').write_text(json.dumps(dict(rows=rows,fixed_vmax=vmax,selected=sorted(chosen),
                                                       fixed_scale='global 99th-percentile maximum across samples'),indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
