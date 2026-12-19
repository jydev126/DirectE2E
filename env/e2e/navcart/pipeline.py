"""One coordinator on 5090 and one command-whitelisted CPU worker on shared storage."""
if __name__ == '__main__':
    from env.e2e.v4_1.entry import main as launch
    launch('n', 'train')
    raise SystemExit(0)

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import time
import traceback
from .watch import AUTO, CFG, ROOT, TRAIN, decisions, digest, dump, load, lock, verify

HERE = Path('env/e2e/navcart')
CART = Path('configs/e2e/navsim_v4l_navcart.json')
CONFIGS = dict(v4l=CFG,navcart=CART)
STATE = AUTO/'state.json'
REQUEST = AUTO/'request.json'
CPU_STEPS = ('epdms','smoke','full','register_navtest','register_navhard')
STOP = AUTO/'STOP'
RUN = ['bash',str(HERE/'run.sh')]
ONNX = AUTO.parent/'onnx'
RECOVER = 'bash env/e2e/navcart/control.sh resume'
TRANSIENT = ('Stale file handle','Input/output error','Connection reset by peer','Resource temporarily unavailable')
GUARD = None


def identity():
    return dict(pid=os.getpid(),pgid=os.getpgrp(),host=socket.gethostname(),
                start_ticks=Path('/proc/self/stat').read_text().split()[21],time=time.time())


def signature(paths):
    return {str(p):digest(p) for p in paths}


def inputs():
    files = [*CONFIGS.values(),*sorted(HERE.glob('*.py')),*sorted(HERE.glob('*.sh')),
             Path('mmdet3d/models/navsim_planner_navcart.py'),Path('env/navsim/eval_all64_pdms.py'),
             ROOT/'source.sha256',Path('env/e2e/v4l_eval.sh')]
    for name in ('v4l_export','v4l_score','v4l_onnx','v4b_train','v4b_stage2','navsim_epdms','navsim_epdms_reference'):
        files.append(Path('env/e2e')/(name+'.py'))
    return signature(files)


def check_hashes(table):
    for p,sha in table.items():
        if digest(p)!=sha:
            raise ValueError('identity mismatch '+p)


def accepted(path,ins):
    if not path.exists():
        return False
    meta = load(path)
    assert meta['rc']==0 and meta['inputs']==ins
    check_hashes(meta['outputs'])
    return True


def run_log(cmd,log,who):
    with log.open('ab',buffering=0) as f:
        f.write(('\n'+time.ctime()+' '+str(cmd)+'\n').encode())
        proc = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                                pass_fds=(GUARD.fileno(),) if GUARD else ())
        dump(AUTO/(who+'.child.json'),dict(pid=proc.pid,pgid=proc.pid,log=str(log),cmd=cmd,time=time.time()))
        while True:
            try:
                rc = proc.wait(timeout=45)
                break
            except subprocess.TimeoutExpired:
                if who=='cpu':
                    dump(AUTO/'cpu.json',dict(identity(),active=str(log),child=proc.pid))
        f.write(f'\nexit={rc} {time.ctime()}\n'.encode())
    return rc


def tail(path,limit=1600):
    if not path.exists():
        return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-limit))
        return f.read().decode(errors='replace')


def cpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    while True:
        dump(AUTO/'cpu.json',identity())
        if (AUTO/'complete.json').exists():
            return
        if STOP.exists() and not (REQUEST.exists() and
                                  not (AUTO/(load(REQUEST)['id']+'.response.json')).exists()):
            time.sleep(10)
            continue
        if REQUEST.exists():
            req = load(REQUEST)
            key,op = req['model'],req['step']
            assert key in CONFIGS and op in CPU_STEPS and str(int(req['id']))==req['id']
            answer = AUTO/(req['id']+'.response.json')
            if not answer.exists():
                print('dispatch',time.ctime(),req)
                cmd = ['bash',str(HERE/'cpu.sh'),str(CONFIGS[key]),key,op]
                try:
                    check_hashes(req['inputs'])
                    log = AUTO/(key+'_'+op+'.log')
                    rc = run_log(cmd,log,'cpu')
                    result = dict(rc=rc,tail=tail(log))
                except Exception:
                    result = dict(rc=1,tail=traceback.format_exc())
                dump(answer,dict(result,request=req,worker=identity()))
                print(time.ctime(),op,result['rc'])
        time.sleep(12)


def delegate(key,op,ins):
    req = dict(model=key,step=op,inputs=ins,id=str(time.time_ns()))
    if REQUEST.exists():
        old = load(REQUEST)
        if not (AUTO/(old['id']+'.response.json')).exists():
            assert old['model']==key and old['step']==op and old['inputs']==ins
            req = old
    answer = AUTO/(req['id']+'.response.json')
    dump(REQUEST,req)
    start = time.time()
    while not answer.exists():
        if time.time()-start>36*3600:
            raise TimeoutError(str(req))
        if time.time()-start>180 and time.time()-load(AUTO/'cpu.json')['time']>180:
            raise RuntimeError('CPU worker heartbeat lost')
        time.sleep(15)
    result = load(answer)
    assert result['request']==req
    if result['rc']:
        print(result['tail'])
    return result['rc']


def devices():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.used',
                                    '--format=csv,noheader,nounits'],text=True).strip().splitlines()
    assert len(rows)==8 and len(set(r.split(',')[1] for r in rows))==8
    assert all('RTX 5090' in r for r in rows)
    return all(int(r.split(',')[-1])<150 for r in rows)


def check_release(kind):
    folder = ONNX/kind
    m = load(folder/'manifest.json')
    assert m['validation_passed'] and m['selected_rate']==1 and m['samples']>=7
    assert m['config']==digest(CART) and m['opset']==17 and m['custom_ops']==[]
    check_hashes({folder/k:v for k,v in m['files'].items()})
    if kind=='best':
        assert m['weights']==load(AUTO/'navcart.json')['best']


class Paused(Exception):
    pass


class Driver:
    def __init__(self):
        self.state = load(STATE) if STATE.exists() else dict(stages={},attempts=[],created=time.time())
        self.state.update(owner=identity(),recovery=RECOVER,status='running',pending={})
        self.state.pop('failure',None)
        self.sources = inputs()
        self.version = hashlib.sha256(json.dumps(self.sources,sort_keys=True).encode()).hexdigest()
        self.state['sources'] = self.sources
        self.active = ''
        self.persist()

    def persist(self):
        dump(STATE,self.state)

    def step(self,key,op,dependencies,outputs,cmd=None,gpu=False,validate=None,optional=False):
        name = key+'_'+op
        marker = AUTO/(name+'.done.json')
        self.active = name
        self.state.update(current=name)
        self.persist()
        if STOP.exists():
            raise Paused()
        ins = signature(dependencies)
        ins['source_sha256'] = self.version
        if accepted(marker,ins):
            self.state['stages'][name] = load(marker)
            self.persist()
            return
        assert inputs()==self.sources
        if op in ('pdms','epdms','smoke','full','oracle','best','train') and validate:
            # The producing command may have committed just before a driver interruption.
            if all(path.is_file() for path in outputs):
                validate()
                row = dict(name=name,start=time.time(),end=time.time(),inputs=ins,rc=0,
                           outputs=signature(outputs),revalidated=True)
                dump(marker,row)
                self.state['stages'][name] = row
                self.persist()
                return
        if shutil.disk_usage('.').free<100*2**30:
            raise OSError('under 100 GiB free')
        if gpu:
            while not devices():
                if STOP.exists():
                    raise Paused()
                print('waiting for idle 8x5090')
                time.sleep(60)
        log = AUTO/(name+'.log')
        live = AUTO/'next.link'
        live.unlink(missing_ok=True)
        live.symlink_to(log.name)
        live.replace(AUTO/'live.log')
        for attempt in range(3):
            row = dict(name=name,start=time.time(),inputs=ins,log=str(log),attempt=attempt+1)
            self.state['attempts'].append(row)
            self.persist()
            print(time.ctime(),'start',name)
            try:
                if cmd is None:
                    rc = delegate(key,op,{k:v for k,v in ins.items() if k!='source_sha256'})
                elif callable(cmd):
                    with log.open('a') as f:
                        print(time.ctime(),name,file=f)
                    rc = cmd()
                else:
                    rc = run_log(cmd,log,'main')
                row.update(rc=rc)
                if STOP.exists() and op=='train' and rc==0 and not outputs[0].is_file():
                    raise Paused()
                if rc:
                    raise RuntimeError(f'{name} exit={rc} '+tail(log))
                if validate:
                    validate()
                row.update(outputs=signature(outputs),end=time.time())
                dump(marker,row)
                self.state['stages'][name] = row
                self.persist()
                print(time.ctime(),'passed',name)
                return
            except Paused:
                raise
            except Exception as exc:
                row.update(end=time.time(),rc=row.get('rc') or 1,error=traceback.format_exc())
                self.persist()
                print(row['error'])
                if attempt<2 and (any(word in str(exc) for word in TRANSIENT) or
                                  (isinstance(exc,OSError) and exc.errno in (5,116,110))):
                    time.sleep(30*(attempt+1))
                    continue
                if optional:
                    self.state['pending'][name] = str(exc)
                    self.persist()
                    return
                raise

    def evaluate(self,key):
        cfg = CONFIGS[key]
        c = load(cfg)
        root = Path(c['eval_dir'])
        train = Path(c['work_dir'])/'train'
        file = AUTO/('adopted.json' if key=='v4l' else 'navcart.json')
        decision = load(file)
        assert verify(c,{})['history']==decision['history']
        best = decision['best']
        assert best==load(train/'best.json')
        last = train/f"epoch_{decision['last']['epoch']}.pth"
        assert decision['best']==max(load(train/'curve.json'),key=lambda x:x['pdms'])
        if not (train/'last.pth').exists():
            (train/'last.pth').symlink_to(last.name)
        assert (train/'last.pth').samefile(last)
        deps = [file,cfg,train/'best.json']
        for mode,n in [('navtest',12146),('smoke',32),('full',5912)]:
            out = root/('navtest' if mode=='navtest' else 'navhard/'+mode)
            if out.exists() and any(out.glob('rank_*.npz')) and not any(
                    r['name']==key+'_infer_'+mode for r in self.state['attempts']):
                raise FileExistsError(f'Unowned evaluation data: {out}')
            out.mkdir(parents=True,exist_ok=True)
            shutil.chown(out,group='yjy_shared')
            out.chmod(0o2775)
            assert out.stat().st_mode & stat.S_IWGRP
            shards = [out/f'rank_{i}.json' for i in range(8)]
            def check_pool():
                assert sum(load(p)['frames'] for p in shards)==n
                assert all(load(p)['binding']['checkpoint']==best['checkpoint_sha256'] for p in shards)
            self.step(key,'infer_'+mode,deps+([root/'navhard/smoke/passed.json'] if mode=='full' else []),
                      shards,RUN+['ddp' if mode=='navtest' else 'hard','env.e2e.navcart.infer','--mode',mode,
                                  '--config',str(cfg),'--checkpoint',str(train/'best.pth')],True,check_pool)
            if mode=='navtest':
                def v1():
                    f = load(out/'frozen.json')
                    assert f['frames']==n and f['checkpoint']==best['checkpoint_sha256']
                    assert f['predictions_sha256']==digest(out/'predictions.npz')
                self.step(key,'pdms',deps+shards,[out/'frozen.json',out/'predictions.npz'],
                          RUN+['cpu','-m','env.e2e.navcart.score',str(cfg),key,mode],validate=v1)
                def v2():
                    r = load(out/'verified.json')
                    ref = load(out/'reference/verified.json')
                    assert r['frames']==12146 and r['logs']==136 and ref['passed'] and r['binding']==ref['binding']
                    assert r['results'][key]['sha256']==digest(out/(key+'.csv'))
                self.step(key,'epdms',[out/'frozen.json',out/'predictions.npz'],
                          [out/'verified.json',out/'reference/verified.json',out/(key+'.csv')],validate=v2,
                          optional=True)
                def oracle():
                    proof = load(out/'oracle/official.json')
                    assert proof['frames']==12146 and proof['selected_max_error']<1e-6
                    assert digest(out/'oracle/official.npz')==proof['sha256']
                self.step(key,'oracle',shards+[out/'frozen.json'],[out/'oracle/official.json'],
                          RUN+['cpu','-m','env.e2e.navcart.oracle',str(out)],validate=oracle,optional=True)
            else:
                def hard():
                    p = load(out/'passed.json')
                    assert p['passed'] and p['valid']==p['frames']==n and p['model']==key
                    assert load(out/'inference_verified.json')['checkpoint']==best['checkpoint_sha256']
                    check_hashes({out/k:v for k,v in p['hashes'].items()})
                self.step(key,mode,shards+deps,[out/'passed.json',out/'inference_verified.json'],validate=hard,
                          optional=mode=='full')
            if mode=='smoke':
                continue
            split = 'navtest' if mode=='navtest' else 'navhard'
            self.step(key,'labels_'+split,shards,[out/'geometry.json',out/'geometry.npz'],
                      RUN+['cpu','-m','env.e2e.navcart.labels',str(out),split],optional=True)
            marks = [out/'verified.json',out/'oracle/official.json'] if mode=='navtest' else [out/'passed.json']
            registration = AUTO/f'{key}_{split}_registered.json'
            if all(p.exists() for p in marks):
                if (out/'geometry.json').exists():
                    marks.append(out/'geometry.json')
                stage = key+'_register_'+split
                if stage in self.state['stages'] and (AUTO/(stage+'.done.json')).is_file():
                    # Re-register a previously incomplete snapshot after missing GT is recovered.
                    if str(out/'geometry.json') not in self.state['stages'][stage]['inputs'] and (out/'geometry.json').exists():
                        (AUTO/(stage+'.done.json')).replace(AUTO/(stage+'.partial.json'))
                self.step(key,'register_'+split,deps+marks+shards,[registration],optional=True)
            else:
                self.state['pending'][key+'_register_'+split] = 'missing score confirmation'
            dump(out/'replay_manifest.json',dict(model=c['planner'],split=split,epoch=best['epoch'],weight='EMA',
                 checkpoint=best['checkpoint_sha256'],config=digest(cfg),code=self.version,
                 shards=[load(p) for p in shards],frames=n,score_files=signature([p for p in marks if p.exists()]),
                 replay=load(registration) if registration.exists() else None))

    def run(self):
        assert __debug__
        if (AUTO/'complete.json').exists():
            check_hashes({AUTO/k:v for k,v in load(AUTO/'complete.json').items()})
            self.state.update(status='complete')
            self.persist()
            return
        for proof in ['profile256','export256','preflight','cpu_preflight']:
            assert (AUTO/(proof+'.exit')).read_text().strip()=='0',proof
        assert load(AUTO/'profile.json')['config']==digest(CART)
        check_release('preview')
        subprocess.run(['sha256sum','-c',str(ROOT/'source.sha256')],check=True)
        for i in range(30):
            if (AUTO/'cpu.json').is_file() and time.time()-load(AUTO/'cpu.json')['time']<120:
                break
            time.sleep(2)
        else:
            raise RuntimeError('missing CPU worker heartbeat')
        assert not list((ROOT/'acceptance').glob('*.ready'))
        assert all((AUTO/(k+'.exit')).read_text().strip()=='0' for k in ['backward','hard_data'])
        if not (AUTO/'handoff.json').exists():
            assert not (ROOT/'run.exit').exists() or (AUTO/'adopted.json').exists()
            dump(AUTO/'handoff.json',identity())
        proofs = [AUTO/(k+'.log') for k in ['tests','backward','preflight','hard_data','cpu_preflight','profile256','export256']]
        self.state['preflight'] = dict(rc=0,proofs=signature(proofs),inputs=self.version,
             outputs=signature([AUTO/'profile.json',ONNX/'preview/manifest.json']),
             start=min(p.stat().st_ctime for p in proofs),end=max(p.stat().st_mtime for p in proofs))
        self.persist()
        def adopt():
            while not (AUTO/'adopted.json').exists():
                if (AUTO/'watch_error.json').exists():
                    raise RuntimeError(load(AUTO/'watch_error.json'))
                if STOP.exists():
                    raise Paused()
                try:
                    free = lock(AUTO/'watch.lock')
                except BlockingIOError:
                    time.sleep(15)
                else:
                    free.close()
                    if not (AUTO/'adopted.json').exists():
                        raise RuntimeError('watch exited without validated completion')
            return 0
        self.step('v4l','adopt',[ROOT/'source.sha256',CFG],[AUTO/'adopted.json'],adopt)
        self.evaluate('v4l')
        gate = AUTO.parent/'gate_100/summary.json'
        def smoke():
            for micro in (4,2):
                log = AUTO/'navcart_gate.log'
                offset = log.stat().st_size
                rc = run_log(RUN+['ddp','env.e2e.navcart.train','gate',str(micro)],log,'main')
                if not rc:
                    proof = load(gate)
                    assert proof['passed'] and proof['updates']==100 and proof['micro']==micro
                    return 0
                if 'out of memory' not in log.read_bytes()[offset:].decode(errors='replace').lower():
                    return rc
            return rc
        self.step('navcart','gate',[CART,ONNX/'preview/manifest.json',AUTO/'profile.json'],[gate],smoke,True)
        self.step('navcart','train',[CART,gate],[AUTO/'navcart.json',AUTO.parent/'train/curve.json'],
                  RUN+['ddp','env.e2e.navcart.train','train',str(load(gate)['micro'])],True)
        self.evaluate('navcart')
        self.step('navcart','best',[CART,AUTO/'navcart.json'],[ONNX/'best/manifest.json'],
                  RUN+['cpu','-m','env.e2e.navcart.export','best'],validate=lambda:check_release('best'))
        self.summarize()

    def summarize(self):
        summary = dict(profile=load(AUTO/'profile.json'),onnx=load(ONNX/'best/manifest.json'),
                       pending=self.state['pending'],code=self.version)
        report = ['# V4-L 与 V4L-Navcart','', '按完整 navtrain-val EMA PDMS 选轮。各指标为原始 0–1 分数。','']
        for key,cfg in CONFIGS.items():
            c = load(cfg)
            root = Path(c['eval_dir'])
            record = load(AUTO/('adopted.json' if key=='v4l' else 'navcart.json'))
            for name,f in [('v1','navtest/frozen.json'),('v2','navtest/verified.json'),
                           ('hard','navhard/full/passed.json'),('oracle','navtest/oracle/official.json')]:
                if (root/f).exists():
                    record[name] = load(root/f)
            summary[key] = record
            best = record['best']
            report.extend([f"## {c['planner']} · Ep{best['epoch']} EMA",f"停止原因 {record['reason']}，验证 PDMS {best['pdms']:.6f}。",
                           f"navtest PDMS {record['v1']['v1']['metrics']['PDMS']:.6f}。",
                           f"单阶段 {record.get('v2',{}).get('results',{}).get(key,{}).get('mean',{}).get('EPDMS','待核验')}，"
                           f"Oracle {record.get('oracle',{}).get('oracle_pdms','待核验')}。",
                           f"双阶段 {record.get('hard',{}).get('scores','待核验')}。",''])
        report.extend(['八摄 960×560，四帧，304×208 BEV。FP32 opset 17 CPU 对拍通过，未验证 QNN 或实板性能。',
                       '未完成项 '+str(summary['pending'])])
        dump(AUTO/'summary.json',summary)
        tmp = AUTO/'report.tmp'
        tmp.write_text('\n'.join(report)+'\n')
        tmp.replace(AUTO/'report.md')
        self.state.update(status='partial' if summary['pending'] else 'complete',current='summary')
        self.persist()
        if not summary['pending']:
            dump(AUTO/'complete.json',{k:digest(AUTO/k) for k in ['summary.json','report.md']})


def main():
    global GUARD
    role = sys.argv[1]
    if role=='status':
        if STATE.exists():
            state = load(STATE)
            print({k:state.get(k) for k in ('owner','status','current','pending','failure','recovery')})
            print('passed',list(state['stages']))
            print('stop requested',STOP.exists())
            for role in ('main','cpu','watch'):
                try:
                    with lock(AUTO/(role+'.lock')):
                        print(role,'idle')
                except (BlockingIOError, PermissionError):
                    print(role,'locked or remote')
        for name in ['watch','cpu','main.child','cpu.child','adopted','navcart','watch_error']:
            p = AUTO/(name+'.json')
            if p.exists():
                x = load(p)
                print(name,{k:v for k,v in x.items() if k!='history'})
                if 'history' in x:
                    print([(r['epoch'],round(r['pdms'],7),r['declines']) for r in x['history']])
        print(tail(TRAIN/'run.log',250),tail(AUTO/'live.log',600))
        if (AUTO.parent/'train/curve.json').exists():
            print('Navcart EMA',load(AUTO.parent/'train/curve.json'))
        return
    assert role in ('main','cpu')
    try:
        GUARD = lock(AUTO/(role+'.lock'))
    except BlockingIOError:
        print('already active',role)
        return
    print(role,identity())
    if role=='cpu':
        cpu()
        return
    driver = Driver()
    try:
        driver.run()
    except Paused:
        driver.state.update(status='paused')
        driver.persist()
    except Exception:
        driver.state.update(status='failed',failure=traceback.format_exc())
        driver.persist()
        raise
