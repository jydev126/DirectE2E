"""V3-A two-stage driver. Single gate, no tuning, retries or test split."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from env.e2e.v3_gate import GATE


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def status(stage, **details):
    value = dict(stage=stage, time=datetime.datetime.now().astimezone().isoformat(), pid=os.getpid(), **details)
    write(a.work/GATE/'pipeline_status.json', value)
    print(json.dumps(value), flush=True)


def run(stage, module, args, ddp=False, **details):
    launch = ['bash', 'env/navsim/launch_v2a.sh']
    if ddp:
        launch += ['-m','torch.distributed.run','--standalone','--max_restarts=0','--nproc_per_node=4']
    cmd = launch + ['-m', module] + list(map(str,args))
    log = a.work / GATE / f'{stage}.log'
    with log.open('w') as f:
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        status(stage, child=child.pid, log=str(log), command=cmd, **details)
        code = child.wait()
    if code:
        raise RuntimeError(f'{stage} exited {code}, see {log}')


def main():
    cfg = read(a.config)
    assert Path(cfg['visual_config']).resolve() == a.config.resolve()
    assert cfg['loss_weights'] == dict(depth=.5,rec=1.,road=15.,veh=25.,smooth=.15,scorer=1.)
    gate_dir = a.work / GATE
    assert cfg['energy'] == dict(alpha_col=1.5,alpha_hw=.5,w_im=.10,w_prog=0.,w_jerk=.02)
    assert cfg['val_epochs'] == [2,4,6,8,10,11,12]
    assert a.work == Path('work_dirs/e2e/navsim_v3_potential')
    assert a.eval == Path('eval_results/e2e/navsim_v3_potential')
    assert a.metric == Path('work_dirs/navsim/metric_cache_navtrain')
    base = ['--work',a.work,'--eval',a.eval]
    common = base + ['--config',a.config]
    model = common + ['--nuimages',a.nuimages]
    audit_path = a.work/'data_audit.json'
    if not audit_path.exists():
        run('audit','env.e2e.v3_data',[a.config,audit_path])
    audit = read(audit_path)
    assert audit['token_order_checked'] and audit['all']['frames']==103288
    assert audit['cache_identity'] == sha(Path(cfg['cache'])/'identity.json')
    for split, digest in audit['manifests'].items():
        assert digest == sha(Path(cfg['manifests'])/f'{split}_manifest.json')
    head = Path('mmdet3d/models/fbbev/planner_head')
    sources = [a.config, *sorted(Path('env/e2e').glob('v3_*.py')), Path('env/tests/test_navsim_v3.py'),
               *[head / name for name in ('navsim_v3_planner_head.py','physical_potential_losses.py','v3_sampling.py',
                    'navsim_mmp_head.py','navsim_listwise_scorer.py','mmp_geometry.py','navsim_losses.py')],
               *[Path('env/navsim') / name for name in ('data.py','v2a_data.py','device_guard.py','device_guard.c',
                    'launch_v2a.sh','eval_all64_pdms.py','training_monitor.py','train.py','visual_config.py')],
               Path('mmdet3d/models/navsim_planner_v2a.py'),
               *[head.parent/'view_transformation'/name for name in ('navsim_projection.py','fb_mmp_projection.py')]]
    hashes = {str(p):sha(p) for p in sources}
    prior = read(a.work/'release.json')
    assert sha(a.work/'source_snapshot.tar.gz') == prior['snapshot']
    with tarfile.open(a.work/'source_snapshot.tar.gz','r:gz') as old:
        original = json.load(old.extractfile(str(a.config)))
    assert dict(original, loss_weights=cfg['loss_weights']) == cfg
    for path, digest in prior['source_sha256'].items():
        if path.startswith('mmdet3d/'):
            assert hashes[path] == digest, path
    snapshot = gate_dir/'source_snapshot.tar.gz'
    with tarfile.open(snapshot,'w:gz') as archive:
        for path in sources:
            archive.add(path)
    units = gate_dir/'units.json'
    run('units','env.tests.test_navsim_v3',['--config',a.config,'--nuimages',a.nuimages,'--out',units])
    tests = read(units)
    assert tests['passed'] and tests['tests'] >= 11 and {'direction','weight_linearity'} <= tests.keys()
    release = dict(base_commit=a.base_commit, source_sha256=hashes, snapshot=sha(snapshot), audit=audit,
                   unit_sha256=sha(units), config_sha256=sha(a.config), nuimages_sha256=sha(a.nuimages),
                   anchor_sha256=sha(Path(cfg['cache'])/'navtrain_anchors_64_disp.npy'))
    write(gate_dir/'release.json', release)
    run(GATE,'env.e2e.v3_train',model+['--stage',GATE],ddp=True)
    gate = read(gate_dir/'summary.json')
    if not gate['passed']:
        failures = [k for k,v in gate['checks'].items() if not v]
        status('paused_gate', failures=failures)
        run('gate_report','env.e2e.v3_report',base)
        status('paused_gate', failures=failures)
        return
    assert all(sha(p)==d for p,d in hashes.items())
    run('train','env.e2e.v3_train',model+['--stage','train'],ddp=True,
        tb=str((a.work/'train/tb').resolve()), train_hours=gate['train_hours_12_epochs'])
    run('official','env.e2e.v3_official',common+['--metric',a.metric])
    run('depth','env.e2e.v3_depth',model)
    run('report','env.e2e.v3_report',base)
    status('complete_val_only', summary=str(a.eval/'val_summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('config','work','eval','nuimages','metric'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--base-commit', required=True)
    a = parser.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    lock = (a.work/'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (a.work/GATE).mkdir(exist_ok=True)
    if (a.work/GATE/'iterations.jsonl').exists() or (a.work/'train').exists():
        raise FileExistsError('Refusing to restart or overwrite a run')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    try:
        main()
    except Exception as error:
        status('stopped_error', error=str(error))
        raise
