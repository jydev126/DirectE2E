"""Full cache shape, finite-value, split, NMS and online safety audit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from env.navsim.build_v2a_cache import ARRAYS
from mmdet3d.models.fbbev.planner_head.navsim_losses import geometry


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda'); a=p.parse_args(); torch.set_num_threads(1)
    if a.device!='cpu':
        from env.navsim.device_guard import initialize_guard
        initialize_guard()
    identity=json.loads((a.cache/'identity.json').read_text()); summary=json.loads((a.cache/'manifest.json').read_text())
    assert summary['complete'] and summary['frames']==103288
    assert hashlib.sha256((a.cache/'identity.json').read_bytes()).hexdigest()==summary['identity_sha256']
    arrays={name:np.load(a.cache/(name+'.npy'),mmap_mode='r') for name in ARRAYS}
    targets=np.load(a.cache/'targets.npy',mmap_mode='r'); train=np.array(identity['splits'])=='train'
    for name,(dtype,shape) in ARRAYS.items():
        assert arrays[name].shape==(103288,*shape) and arrays[name].dtype==np.dtype(dtype),(name,arrays[name].shape)
    class_counts=np.zeros(4,np.int64); pseudo=0; det_count=0; future_count=0
    for start in range(0,103288,64):
        end=min(start+64,103288); block={k:np.array(v[start:end]) for k,v in arrays.items()}
        for name,value in block.items(): assert np.isfinite(value).all(),(start,name)
        assert (block['semantics']<16).all()
        boxes=block['det_boxes'][block['det_valid_mask']]
        assert ((boxes[:,:2]>=[-16,-32])&(boxes[:,:2]<[48,32])).all() and (boxes[:,3:6]>0).all()
        assert np.isin(boxes[:,9],[0,1,2,3]).all()
        class_counts+=np.bincount(boxes[:,9].astype(int),minlength=4); det_count+=len(boxes)
        future_count+=int(block['future_valid'].sum())
        valid=block['pseudo_valid']; ps=block['pseudo']; gt=targets[start:end,:,:2]
        dist=np.linalg.norm(ps-gt[:,None],axis=-1).mean(-1)
        assert (dist[valid]>=1-1e-5).all()
        pair=np.linalg.norm(ps[:,:,None]-ps[:,None,:],axis=-1).mean(-1)
        pairs=valid[:,:,None]&valid[:,None,:]&~np.eye(6,dtype=bool)[None]
        assert (pair[pairs]>=1.5-1e-5).all()
        labels={k:torch.from_numpy(v).to(a.device) for k,v in block.items() if k in ('future_boxes','future_valid','sdf','has_valid_map')}
        with torch.no_grad(): result=geometry(torch.from_numpy(ps).to(a.device),labels)
        safe=(result['nc']&result['dac']).cpu().numpy()
        assert safe[valid].all(),f'Unsafe cached pseudo at block {start}'
        pseudo+=int(valid.sum())
        if start%4096==0: print(json.dumps(dict(event='cache_audit',frames=end)),flush=True)
    weights=arrays['sample_weight']; error=arrays['e_kin']; tau=summary['tau_kin']
    assert np.array_equal(weights,np.where(train&(error>tau),2.5,1).astype(np.float32))
    result=dict(**summary,all_shapes_finite=True,all_pseudo_online_nc_dac_passed=True,all_nms_passed=True,
                total_detections=det_count,detection_class_counts=class_counts.tolist(),future_valid_steps=future_count,
                total_pseudo=pseudo,weighted_train=int((weights[train]>1).sum()),val_unweighted=True,
                artifact_sha256={name:hashlib.sha256((a.cache/name).read_bytes()).hexdigest() for name in
                 ('navtrain_anchors_64.npy','navtrain_anchors_64_disp.npy','navtrain_vocab_1024.npy')})
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'cache_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
