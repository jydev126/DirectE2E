"""Balanced native DrivoR control; validates adaptation without changing rerank rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from env.e2e.navsim_drivor_rerank import load_model, digest
from env.e2e.navsim_scorer_experiments import _official_one, FIELDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','packages','checkpoint','table','cache-dir','out']:p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();t0=time.perf_counter()
    import torch,yaml
    from env.navsim.device_guard import initialize_guard
    from env.navsim.evaluate import balanced_subset
    from navsim.common.dataloader import SceneLoader,MetricCacheLoader
    from navsim.common.dataclasses import SceneFilter,SensorConfig
    proof=initialize_guard();torch.cuda.set_device(0);device=torch.device('cuda',0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    model,builder,config,identity=load_model(args.source,args.packages,args.checkpoint,device)
    sp=Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec=yaml.safe_load(sp.read_text());records=balanced_subset(spec)
    tokens=[x['token'] for x in records];spec={k:v for k,v in spec.items() if not k.startswith('_')};spec['tokens']=tokens
    sensor=SensorConfig(**{k:list(config[k]) for k in ['cam_f0','cam_b0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','lidar_pc']})
    loader=SceneLoader(Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/test',
        Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test',SceneFilter(**spec),sensor)
    caches=MetricCacheLoader(args.cache_dir).metric_cache_paths;poses=[]
    args.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for i,tok in enumerate(tokens):
            f={k:v[None].to(device) for k,v in builder.compute_features(loader.get_agent_input_from_token(tok)).items()}
            out=model(f);pose=out['trajectory'][0].cpu().numpy()
            if not np.isfinite(pose).all():raise ValueError('Nonfinite native control')
            poses.append(pose)
            if (i+1)%25==0 or i+1==len(tokens):print(f'[DrivoR native control] {i+1}/{len(tokens)} seconds={time.perf_counter()-t0:.1f}',flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        scores=list(pool.map(_official_one,[(tok,str(caches[tok]),pose) for tok,pose in zip(tokens,poses,strict=True)],chunksize=4))
    actual=np.array([[s[k] for k in FIELDS] for s in scores]);assert np.isfinite(actual).all()
    table=np.load(args.table);idx={t:i for i,t in enumerate(table['tokens'])};indices=np.array([idx[t] for t in tokens]);base=table['metrics'][indices,table['selected'][indices]]
    rerank=np.load(args.out.parent/'drivor/rerank.npz');assert np.array_equal(rerank['tokens'],table['tokens'])
    r=table['metrics'][indices,rerank['selected'][indices]]
    summary=dict(samples=len(tokens),logs=len(records),selection='one temporal midpoint per official navtest log',
        native_metrics={k:float(actual[:,i].mean()) for i,k in enumerate(FIELDS)},
        depth_original_metrics={k:float(base[:,i].mean()) for i,k in enumerate(FIELDS)},
        external_rerank_metrics={k:float(r[:,i].mean()) for i,k in enumerate(FIELDS)},
        checkpoint_sha256=identity['checkpoint_sha256'],proof=proof,source_sha256=digest(__file__),seconds=time.perf_counter()-t0,
        limitation='136-token control only; not reproduction of published full-navtest DrivoR score')
    np.savez(args.out/'control.npz',tokens=np.array(tokens),poses=np.stack(poses),metrics=actual)
    (args.out/'verified.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
