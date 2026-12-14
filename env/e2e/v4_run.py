"""V4 promotion driver. Guarded units -> 100 updates -> detached training only."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from env.e2e.v4_gate import GATE,decide


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def status(stage,**info):
    value = dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**info)
    write(a.work/'pipeline_status.json',value)
    print(json.dumps(value),flush=True)


def launch(stage,module,args,ddp=False,background=False):
    cmd = ['bash','env/navsim/launch_v2a.sh']
    if ddp:
        cmd += ['-m','torch.distributed.run','--standalone','--max_restarts=0','--nproc_per_node=4']
    cmd += ['-m',module,*map(str,args)]
    log = a.work / ('train' if background else GATE) / (stage+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as f:
        child = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                 start_new_session=background,close_fds=True)
        info = dict(child=child.pid,log=str(log),command=cmd)
        if background:
            info.update(tb=str(a.work/'train/tb'),checkpoint_dir=str(a.work/'train'),
                        gate_hours=read(a.work/GATE/'summary.json')['train_hours_12_epochs'])
            write(a.work/'train/launch.json',info)
        status(stage,**info)
        if not background:
            return child.wait()
    return 0


def verify(cfg):
    gate = read(a.work/'gate_a/summary.json')
    if not gate['passed'] or not all(gate['checks'].values()):
        raise ValueError('Gate A failed')
    assert gate['geometry_sources']==[sha('env/e2e/build_v4_control_anchors.py'),
                                     sha('mmdet3d/models/fbbev/planner_head/kinematic_bicycle.py')]
    assert gate['anchor']['sha256']==sha(cfg['control_anchors'])
    road = Path(cfg['road_cache'])
    assert gate['road_manifest']==sha(road/'manifest.json')
    manifest = read(road/'manifest.json')
    assert manifest['binding']==sha(road/'identity.json')
    identity = read(road/'identity.json')
    assert identity['source']==sha('env/navsim/build_road_sdf_v4.py')
    assert identity['row_identity']==sha(Path(cfg['cache'])/'identity.json')
    assert identity['index_sha256']==sha(cfg['index'])
    for split,digest in identity['manifests'].items():
        assert sha(Path(cfg['manifests'])/(split+'_manifest.json'))==digest
    assert identity['manifests']=={'train':gate['anchor']['train_manifest'],'val':gate['val_manifest']}
    def check(pair):
        k,record = pair
        base = road/'shards'/f'{k:04d}'
        return sha(base.with_suffix('.json'))==record['metadata'] and sha(base.with_suffix('.npy'))==record['sha256']
    assert len(manifest['shards'])==404
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(check,enumerate(manifest['shards'])))
    return identity


def run():
    cfg = read(a.config)
    assert Path(cfg['visual_config']).resolve()==a.config.resolve()
    assert a.work==Path(cfg['work_dir'])==Path('work_dirs/e2e/navsim_v4_kinematic')
    assert a.eval==Path(cfg['eval_dir'])==Path('eval_results/e2e/navsim_v4_kinematic')
    assert cfg['energy']==dict(alpha_road=1.5,alpha_col=1.5,alpha_hw=.5,w_im=.1,w_prog=0.,w_jerk=.02)
    assert cfg['loss_weights']==dict(depth=.5,rec=1.,road=15.,veh=25.,smooth=.5,scorer=1.)
    assert cfg['val_epochs']==[2,4,6,8,10,11,12]
    for k in ('grid_config','model','normalize_cfg','lr','backbone_lr','epochs','global_batch_size',
              'per_device_batch_size','ema_decay','seed','warmup_steps','amp','deterministic','grad_clip',
              'detach_history','align_prev_bev','tf32_matmul','tf32_cudnn','use_aux_heads'):
        assert cfg[k]==read('configs/e2e/navsim_v3_potential.json')[k]
    gate_dir = a.work/GATE
    status('verify_gate_a')
    audit = verify(cfg)
    gate_dir.mkdir(exist_ok=False)
    head = Path('mmdet3d/models/fbbev/planner_head')
    sources = [a.config,*sorted(Path('env/e2e').glob('v4_*.py')),
               Path('env/e2e/build_v4_control_anchors.py'),Path('env/tests/test_navsim_v4.py'),
               *[Path('env/e2e')/f'v3_{name}.py' for name in ('data','runtime','val','official')],
               *[head/name for name in ('kinematic_bicycle.py','navsim_v4_planner_head.py','navsim_v3_planner_head.py',
                   'navsim_mmp_head.py','physical_potential_losses.py','v3_sampling.py','mmp_geometry.py',
                   'navsim_losses.py','navsim_listwise_scorer.py')],
               *[Path('env/navsim')/name for name in ('build_road_sdf_v4.py','launch_v2a.sh','device_guard.c',
                  'device_guard.py','train.py','training_monitor.py','data.py','v2a_data.py','visual_config.py')],
               Path('mmdet3d/models/navsim_planner_v2a.py'),
               *[head.parent/'view_transformation'/name for name in ('navsim_projection.py','fb_mmp_projection.py')]]
    hashes = {str(p):sha(p) for p in sources}
    snapshot = gate_dir/'source_snapshot.tar.gz'
    with tarfile.open(snapshot,'x:gz') as tar:
        for p in sources:
            tar.add(p)
    units = gate_dir/'units.json'
    common = ['--config',a.config,'--nuimages',a.nuimages]
    code = launch('units','env.tests.test_navsim_v4',common+['--out',units])
    if code or not read(units)['passed']:
        status('paused_units',code=code,log=str(gate_dir/'units.log'))
        return
    assert read(units)['tests']>=11
    release = dict(base_commit=a.base_commit,source_sha256=hashes,snapshot=sha(snapshot),audit=audit,
                   gate_a=sha(a.work/'gate_a/summary.json'),road_manifest=sha(Path(cfg['road_cache'])/'manifest.json'),
                   config_sha256=sha(a.config),nuimages_sha256=sha(a.nuimages),unit_sha256=sha(units),
                   anchor_sha256=sha(cfg['control_anchors']))
    write(gate_dir/'release.json',release)
    args = common+['--work',a.work,'--eval',a.eval]
    if launch(GATE,'env.e2e.v4_train',args+['--stage',GATE],ddp=True):
        raise RuntimeError('Probe stopped before 100 completed updates')
    rows = [json.loads(line) for line in (gate_dir/'iterations.jsonl').read_text().splitlines()]
    proofs = [read(gate_dir/f'device_rank{i}.json') for i in range(4)]
    decision = decide(rows,read(units),proofs,2660)
    assert decision==read(gate_dir/'summary.json')
    if not decision['passed']:
        status('paused_gate_b',failures=[k for k,v in decision['checks'].items() if not v])
        return
    assert all(sha(k)==v for k,v in hashes.items())
    assert not (a.work/'train').exists()
    launch('train','env.e2e.v4_train',args+['--stage','train'],ddp=True,background=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('config','work','eval','nuimages'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--base-commit',required=True)
    a = p.parse_args()
    assert a.work==Path('work_dirs/e2e/navsim_v4_kinematic')
    lock = (a.work/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (a.work/GATE).exists() or (a.work/'train').exists():
        raise FileExistsError('Refusing to restart a gate or a training job')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    try:
        run()
    except Exception as exc:
        status('stopped_error',error=repr(exc))
        raise

