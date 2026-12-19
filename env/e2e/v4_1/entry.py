"""Single model entry points use the queue lock and the published GT."""
import argparse,fcntl,os,sys
from pathlib import Path
from .recipes import config,config_path,MODELS,PLAN,GT
from .io import ROOT,read,sha
from .queue import RUN,execute,main as worker

def main(k,default='train'):
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',nargs='?',default=None)
    parser.add_argument('--stage',dest='action')
    parser.add_argument('--group',choices=['0','1'],default=os.getenv('GPU_GROUP'))
    parser.add_argument('--config')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    cfg=config(k)
    stage=args.action or args.stage or default
    if args.config and Path(args.config).resolve() not in (config_path(k).resolve(),
            Path('configs/e2e/navsim_v'+MODELS[k]+'.json').resolve()):
        parser.error('Pass the versioned configuration for '+k)
    if stage=='check':
        print(config_path(k),cfg['work_dir'],cfg['cache'],cfg['gt_release'],cfg['world_size'])
        if (ROOT/'release.json').exists(): assert sha(ROOT/'release.json')==GT
        return
    if stage=='units':
        os.execvp('bash',[*RUN,'cpu','-m','unittest','env.e2e.v4_1.test_gt','env.e2e.v4_1.test_pipeline'])
    if 'LOCAL_RANK' in os.environ:
        parser.error('Launch once without torchrun. The queue selects four devices and a free port.')
    if args.group not in ('0','1'):
        parser.error('Select 5090 partition with --group 0 or --group 1')
    if sha(ROOT/'release.json')!=GT: raise ValueError('Unexpected GT release')
    group=args.group
    PLAN.mkdir(parents=True,exist_ok=True)
    root=Path(cfg['work_dir'])
    if stage in ('train','start','run','main','full','resume','start-reviewed'):
        worker(group,k,retry=stage=="resume" or args.resume)
        if read(PLAN/f'{k}.json')['state']!='complete':
            raise RuntimeError('Already claimed or failed. Inspect the queue state before restarting.')
        return
    lock=(PLAN/f'worker{group}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (PLAN/'claims.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if stage in ('gate','gate1','probe'):
            if (PLAN/f'{k}.json').exists() or (root/'gate/run.pid').exists(): raise FileExistsError(root)
            execute(root/'gate',RUN+[group,'train',k,'gate'],3600)
        elif stage=='eval':
            if not read(root/'train/last.json')['done']: raise RuntimeError('Training incomplete')
            execute(root/'accept',RUN+['cpu','-m','env.e2e.v4_1.post',group,k],3*86400)
        else:
            parser.error('Supported stages: check, gate, train, resume, eval')

if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in MODELS: raise SystemExit('Expected one model key')
    main(sys.argv.pop(1))
