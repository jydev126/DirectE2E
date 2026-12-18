"""Read-only CPU probes, no official scores written."""
import os
from pathlib import Path
import sys
from .watch import load,digest

if sys.argv[1]=='cpu':
    import protocol
    import score
    from env.e2e.navsim_epdms_cache import cpu_only,upstream
    cpu_only()
    plan = protocol.read_plan()
    assert protocol.split(protocol.settings())==plan['groups'] and plan['source']['navsim']==upstream()
    assert load('work_dirs/navsim/epdms_navtest/metric_cache/completed.json')
    assert load(protocol.CACHE/'completed.json')['plan']==plan['binding']
else:
    from .model import CONFIG,Dataset,load_config,torch,np
    from . import train,infer,oracle
    from .attribution import explain
    from env.e2e.v4b_stage2 import metadata
    from navsim.common.dataloader import MetricCacheLoader
    from env.navsim import build_road_sdf_v4
    torch.set_num_threads(4)
    cfg = load_config(CONFIG)
    for split in ('train','val'):
        ds = Dataset(cfg,split)
        print(split,len(ds))
    tokens,logs,y,spec = metadata()
    paths = MetricCacheLoader(Path('work_dirs/navsim/metric_cache/navtest')).metric_cache_paths
    assert set(tokens)==set(paths)
    print('cache',len(paths))
    k = tokens[0]
    _,metrics,states = oracle.simulate((k,paths[k],np.tile(y[:1],(64,1,1)).astype('f')))
    print('simulated',metrics.shape,states.shape)
    m = infer.navcart.build_model(cfg,False).eval().requires_grad_(False)
    bev = torch.randn(1,256,208,304)
    x = dict(ego_status=torch.zeros(1,4),command=torch.zeros(1,4))
    pred = m.planner_head(bev,*x.values())
    explain(Path(cfg['work_dir'])/'probe',str(k),m,bev,x,pred)
print('preflight passed',sys.argv[1])
