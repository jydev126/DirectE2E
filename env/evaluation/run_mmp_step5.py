"""Continuous training followed by complete acceptance, fail closed on any error."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);a=p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True);a.eval.mkdir(parents=True,exist_ok=True)
    state=a.run/'pipeline_status.json';python=sys.executable
    def status(stage,**extra):state.write_text(json.dumps(dict(stage=stage,time=time.time(),**extra),indent=2)+'\n')
    def run(cmd,log,devices=None):
        env=os.environ.copy()
        if devices is not None:env['CUDA_VISIBLE_DEVICES']=devices
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as f:
            subprocess.run([python,*map(str,cmd)],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    def parallel(jobs):
        running=[]
        try:
            for cmd,log,devices in jobs:
                log.parent.mkdir(parents=True,exist_ok=True);f=log.open('x');env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices
                proc=subprocess.Popen([python,*map(str,cmd)],stdout=f,stderr=subprocess.STDOUT,env=env);running.append((proc,f,log))
            while any(proc.poll() is None for proc,_,_ in running):
                for proc,_,log in running:
                    if proc.poll() not in [None,0]:raise RuntimeError(f'{log}: exit {proc.returncode}')
                time.sleep(5)
            for proc,_,log in running:
                if proc.returncode:raise RuntimeError(f'{log}: exit {proc.returncode}')
        finally:
            for proc,f,_ in running:
                if proc.poll() is None:proc.terminate();proc.wait()
                f.close()
    try:
        status('training')
        run(['-m','torch.distributed.run','--standalone','--nproc_per_node=4','env/train_mmp.py','train','--out',a.run/'train'],a.run/'training.log','0,1,2,3')
        checkpoint=a.run/'train/iter_10548_ema.pth';assert checkpoint.exists()
        status('paired_inference')
        parallel([(['-m','env.evaluation.mmp_inference','--checkpoint',checkpoint,'--out',a.eval/'predictions','--rank',r,'--shards',4],a.eval/f'inference_{r}.log',str(r)) for r in range(4)])
        status('scoring')
        parallel([(['-m','env.evaluation.mmp_score','--predictions',a.eval/'predictions','--out',a.eval/'scores','--rank',r,'--shards',4],a.eval/f'scoring_{r}.log','') for r in range(4)])
        run(['-m','env.evaluation.mmp_score','--predictions',a.eval/'predictions','--out',a.eval/'scores','--aggregate'],a.eval/'aggregate.log','')
        status('attribution_and_probe_targets')
        parallel([(['-m','env.evaluation.mmp_attribution','--checkpoint',checkpoint,'--out',a.eval/'attribution','--figures','figure/fb_mmp/attribution'],a.eval/'attribution.log','0'),
                  (['-m','env.evaluation.bev_linear_probe','--prepare-targets'],a.eval/'probe_targets.log','')])
        status('linear_probes')
        parallel([(['-m','env.evaluation.bev_linear_probe','--model',name,'--checkpoint',checkpoint,'--out',a.eval/f'probe_{name}'],a.eval/f'probe_{name}.log',str(r)) for r,name in enumerate(['final','initial'])])
        status('report')
        run(['-m','env.evaluation.mmp_report','--run',a.run,'--eval',a.eval],a.eval/'report.log','')
        status('complete')
    except BaseException as e:
        previous=json.loads(state.read_text()) if state.exists() else {}
        status('failed',failed_stage=previous.get('stage'),error=repr(e));raise


if __name__=='__main__':main()
