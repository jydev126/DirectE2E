"""One detached worker per GPU partition. Atomic claims and fail-closed job boundaries."""
import fcntl,os,subprocess,sys,time,traceback
from pathlib import Path
from .recipes import config,PLAN
from .io import read,save

RUN=['bash','env/e2e/v4_1/run.sh']

def execute(path,cmd,timeout):
    path.mkdir(parents=True,exist_ok=True)
    with (path/'run.log').open('a') as log:
        print(time.ctime(),cmd,flush=True)
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (path/'run.pid').write_text(str(p.pid))
        try:
            code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,15)
            p.wait(timeout=120)
            raise
        (path/'run.exit').write_text(str(code))
        if code: raise subprocess.CalledProcessError(code,cmd)

def job(group,k):
    cfg=config(k)
    root=Path(cfg['work_dir'])
    gate=root/'gate'
    if (gate/'run.pid').exists() and not (gate/'run.exit').exists():
        limit=time.time()+2400
        while not (gate/'run.exit').exists():
            if time.time()>limit: raise TimeoutError(gate)
            os.kill(int((gate/'run.pid').read_text()),0)
            time.sleep(3)
    if not (gate/'run.exit').exists():
        execute(gate,RUN+[group,'train',k,'gate'],3600)
    assert int((gate/'run.exit').read_text())==0 and read(gate/'summary.json')['passed']
    if k=='t' and not (root/'cache/full.json').is_file():
        execute(root/'prepare',RUN+[group,'temporal'],86400)
    out=root/'train'
    if not (out/'last.json').exists() or not read(out/'last.json')['done']:
        log=out/'iterations.jsonl'
        if log.exists():
            import json
            # Only fully checkpointed updates are part of the resumed history.
            end=2660*read(out/'last.json')['epoch'] if (out/'last.json').exists() else 0
            saved=log.with_suffix(f'.interrupted-{time.time_ns()}')
            tmp=log.with_suffix('.recovering')
            with log.open() as src,tmp.open('w') as dst:
                for pos in range(1,end+1):
                    line=next(src)
                    assert json.loads(line)['step']==pos
                    dst.write(line)
            import shutil
            shutil.copy2(log,saved)
            tmp.replace(log)
        execute(out,RUN+[group,'train',k,'train'],7*86400)
    assert read(out/'last.json')['done'] and (out/'best.json').is_file()
    execute(root/'accept',RUN+['cpu','-m','env.e2e.v4_1.post',group,k],3*86400)
    assert read(Path(cfg['eval_dir'])/'complete.json')['passed']

def ensure_idle(root):
    # A worker may have died before its detached child. Never spawn a second fit.
    for stage in ('train','prepare','accept'):
        pid=root/stage/'run.pid'
        if not pid.is_file(): continue
        try:
            os.kill(int(pid.read_text()),0)
        except ProcessLookupError:
            continue
        raise RuntimeError(f'Check existing process {pid.read_text().strip()} before resuming {root}')

def main(group,keys=None,*,retry=False):
    assert group in ('0','1') and __debug__
    PLAN.mkdir(parents=True,exist_ok=True)
    lock=(PLAN/f'worker{group}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    errors=[]
    for k in keys or ('lnavdpt' if group=='0' else 'cdvnapt'):
        with (PLAN/'claims.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            file=PLAN/f'{k}.json'
            if file.exists():
                state=read(file)
                allowed=('running','failed') if retry else ('running',)
                if state['group']!=group or state['state'] not in allowed: continue
                ensure_idle(Path(config(k)['work_dir']))
            state=dict(group=group,key=k,pid=os.getpid(),start=time.time(),state='running')
            save(file,state)
        try:
            job(group,k)
            state.update(state='complete')
        except Exception as e:
            traceback.print_exc()
            state.update(state='failed',error=repr(e))
            errors.append(k)
        save(file,dict(state,end=time.time()))
    print('finished',group,errors)
    if errors: raise SystemExit(1)

if __name__=='__main__':
    main(*sys.argv[1:])
