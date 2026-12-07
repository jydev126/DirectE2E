"""Extract original-run config, log and checkpoint metadata without training."""
import json
import argparse
from pathlib import Path
import sys
import torch
from mmcv import Config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import atomic_json, digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--no-ego-run',type=Path,required=True)
p.add_argument('--ego-run',type=Path,required=True)
p.add_argument('--initializer',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
runs={
    'bev_planner.py':a.no_ego_run,
    'bev_planner_ego_query.py':a.ego_run,
}
result={}
for name,folder in runs.items():
    configs={}
    names=['bev_planner_ppu4.py','bev_planner_ppu4_resume.py'] if name=='bev_planner.py' else ['resolved_config.py']
    for filename in names:
        cfg=Config.fromfile(str(folder/filename))
        configs[filename]={k:cfg.get(k) for k in ['optimizer','optimizer_config','lr_config','custom_hooks','runner','seed','resume_from','resume_sampler_progress']}
        configs[filename]['samples_per_gpu']=cfg.data.samples_per_gpu
        configs[filename]['workers_per_gpu']=cfg.data.workers_per_gpu
    checkpoints={}
    for filename in ['iter_6153.pth','iter_7032.pth','iter_10548.pth','iter_10548_ema.pth']:
        path=folder/filename
        try:
            cp=torch.load(path,map_location='cpu',weights_only=False)
            checkpoints[filename]={k:cp.get(k) for k in ['iter','updates','epoch']}
            checkpoints[filename]['meta']={k:cp.get('meta',{}).get(k) for k in ['iter','epoch','seed']}
            opt=cp.get('optimizer',{})
            checkpoints[filename]['optimizer_groups']=[{k:g.get(k) for k in ['lr','initial_lr','weight_decay']} for g in opt.get('param_groups',[])][:2]
            steps=[float(s['step']) for s in opt.get('state',{}).values() if 'step' in s]
            checkpoints[filename]['optimizer_step_range']=[min(steps),max(steps)] if steps else None
            checkpoints[filename]['sha256']=digest(path)
            del cp
        except Exception as e:
            checkpoints[filename]={'error':str(e)}
    logs={}
    for path in folder.glob('*.log.json'):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        train=[r for r in rows if r.get('mode')=='train']
        logs[path.name]=dict(first=train[0],last=train[-1],windows=len(train))
    result[name]=dict(configs=configs,checkpoints=checkpoints,logs=logs)
path=a.initializer
cp=torch.load(path,map_location='cpu',weights_only=False)
result['initializer']=dict(path=str(path),sha256=digest(path),meta_keys=list(cp.get('meta',{})),
                           state_prefixes=sorted({k.split('.')[0] for k in cp['state_dict']}))
(a.out/'initializer_config.txt').write_text(str(cp.get('meta',{}).get('config','')))
atomic_json(a.out/'baselines.json',result)
print('DONE')
