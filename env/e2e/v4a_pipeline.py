"""Execute validated stages in one locked process. Never manage another job's processes."""
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from env.e2e.v4a_policy import (A, B, AUTO, ORIGINAL, STOP, SUFFIX, WORK, check_selection,
                                 evaluation, evidence, finite, gate, protected, read,
                                 record_review, root, save, sha, verify_training_code, write)
from env.e2e.v4a_report import refresh

SHELL = 'env/e2e/v4a_auto_pipeline.sh'
PPU = ['bash', 'env/navsim/launch_v2a.sh', '-Bu', '-c', '''
import os, sys
os.environ["PYTHONPATH"] = os.path.abspath("work_dirs/v5a_runtime/packages")+":"+os.environ["PYTHONPATH"]
os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv[1:]])
''']
TORCHRUN = ['-m', 'torch.distributed.run', '--standalone', '--max_restarts=0', '--nproc_per_node=4']
STATE = dict(pid=os.getpid(), stage='initializing', gates=[], selected=None, started=time.time())


def sources():
    extra = [SHELL, 'env/e2e/v5a_val.py', 'env/e2e/navsim_scorer_experiments.py',
             'env/e2e/navsim_epdms.py', 'env/e2e/navsim_epdms_cache.py', 'env/e2e/listwise_cache.py',
             'env/navsim/launch_v2a.sh', 'env/navsim/device_guard.py', 'env/navsim/device_guard.c',
             'env/e2e/test_v4a.py', 'env/e2e/test_v4a_policy.py', 'mmdet3d/models/navsim_planner_v4a.py']
    files = sorted(Path('env/e2e').glob('v4a_*.py'))+sorted(Path('configs/e2e').glob('navsim_v4a*.json'))
    return {str(p): sha(p) for p in [*files, *extra]}


def stage(name, publish=False, **changes):
    STATE.update(stage=name, updated=time.time(), **changes)
    save(AUTO/'state.json', STATE)
    write(AUTO/'stage', name+'\n')
    print(time.strftime('%F %T'), name, json.dumps(changes), flush=True)
    if publish:
        refresh(STATE)


def steady_stats(rows):
    if (len(rows) != 100 or [r['update'] for r in rows] != list(range(1, 101))
            or not finite(rows) or not all(r['finite'] for r in rows)):
        raise ValueError('Invalid 100-step startup evidence')
    seconds = (rows[99]['timestamp']-rows[9]['timestamp'])/90
    return dict(window=[11, 100], wall_seconds=seconds, epoch_train_minutes=2660*seconds/60,
                production_seconds=statistics.fmean(r['production_seconds'] for r in rows[10:]),
                median_step_seconds=statistics.median(r['step_seconds'] for r in rows[10:]),
                total_windows=[statistics.fmean(r['total'] for r in rows[i:i+20]) for i in range(0, 100, 20)],
                depth_windows=[statistics.fmean(r['losses']['depth'] for r in rows[i:i+20]) for i in range(0, 100, 20)],
                peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows))


def watch(mode):
    out = root(mode)/'train'
    path = out/'iterations.jsonl'
    if path.is_file() and not STATE.get('first20'):
        with path.open() as f:
            lines = [f.readline() for _ in range(20)]
        if all(s.endswith('\n') for s in lines):
            rows = list(map(json.loads, lines))
            base = list(map(json.loads, (gate(mode)/'iterations.jsonl').read_text().splitlines()[:20]))
            assert [r['update'] for r in rows] == list(range(1, 21)) and finite(rows) and all(r['finite'] for r in rows)
            proof = dict(mean=statistics.fmean(r['total'] for r in rows),
                         first10=statistics.fmean(r['total'] for r in rows[:10]),
                         second10=statistics.fmean(r['total'] for r in rows[10:]),
                         finite=True, backend=read(out/'release.json')['backend'],
                         launcher_pid=int((AUTO/'train.pid').read_text()),
                         max_gap=max(abs(a['total']-b['total']) for a,b in zip(rows, base, strict=True)),
                         max_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                         max_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                         workers=[read(out/f'rank_{i}.json')['pid'] for i in range(4)])
            save(AUTO/'first20.json', proof)
            stage('train', publish=True, first20=proof)
    if STATE.get('first20') and not STATE.get('steady'):
        with path.open() as f:
            lines = [f.readline() for _ in range(100)]
        if all(s.endswith('\n') for s in lines):
            stats = steady_stats(list(map(json.loads, lines)))
            save(AUTO/'steady.json', stats)
            stage('train', publish=True, steady=stats)
    if (out/'curve.json').is_file():
        count = len(read(out/'curve.json'))
        if count != STATE.get('validated'):
            stage('train', publish=True, validated=count)


def execute(name, cmd, mode=None):
    stage(name)
    log = AUTO/(name+'.log')
    print('starting', cmd, 'log', log, flush=True)
    with log.open('a', buffering=1) as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        write(AUTO/(name+'.pid'), str(child.pid)+'\n')
        print('pid', child.pid, flush=True)
        while True:
            try:
                rc = child.wait(timeout=12 if mode else None)
                break
            except subprocess.TimeoutExpired:
                try:
                    watch(mode)
                except Exception:
                    # Do not leave an orphaned training job if report publication must be retried.
                    traceback.print_exc()
    write(AUTO/(name+'.exit'), str(rc)+'\n')
    if rc:
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size-120000))
            tail = f.read().decode(errors='replace').lower()
        cause = ('OOM' if 'out of memory' in tail or 'outofmemory' in tail else
                 'nonfinite' if 'nonfinite' in tail else f'exit {rc}')
        raise RuntimeError(f'{name} {cause}，日志 {log}')
    if mode:
        watch(mode)


def preflight(name, mode, exclusive=False):
    label = 'preflight_'+name
    dest = AUTO/(label+'.json')
    flags = ['--exclusive-nccl'] if exclusive else []
    execute(label, PPU+['-m', 'env.e2e.v4a_devices', mode, str(dest)]+flags)
    d = read(dest)
    backend = 'nccl' if exclusive else 'gloo'
    if not d['passed'] or d['backend'] != backend or min(x['free_gib'] for x in d['devices']) < d['minimum_free_gib']:
        raise RuntimeError('Device preflight failed')
    print('PPU 4-7 free GiB', [round(x['free_gib'], 3) for x in d['devices']],
          'peer count', len(d['peers']), 'V5-C step', d['v5c_step'], backend, flush=True)


def units():
    execute('policy_tests', [sys.executable, '-B', '-m', 'env.e2e.test_v4a_policy'])
    proof = AUTO/'units.json'
    if not proof.is_file():
        preflight('units', 'units')
        execute('units', PPU+['-m', 'env.e2e.test_v4a', '--modes'])
    u = read(proof)
    if (not u['passed'] or not u['forward_equivalent'] or any(sha(k) != v for k, v in u['sources'].items())
            or not all(u['modes'][m]['passed'] for m in SUFFIX)):
        raise RuntimeError('Invalid or stale V4-A unit proof')
    stage('units_verified', unit_sha256=sha(proof))


def diagnostic():
    dest = ORIGINAL/'grad_attribution.json'
    try:
        if not dest.exists():
            preflight('attribution', 'attribution')
            execute('attribution', PPU+['-m', 'env.e2e.v4a_attribution'])
        proof = read(dest)
        if (not proof['passed'] or proof['script_sha256'] != sha('env/e2e/v4a_attribution.py')
                or proof['sources'] != read(AUTO/'units.json')['sources']
                or proof['gate_sha256'] != sha(ORIGINAL/'summary.json') or not finite(proof)):
            raise ValueError('Unverified attribution evidence')
        STATE['attribution_sha256'] = sha(dest)
    except Exception as exc:
        traceback.print_exc()
        STATE['attribution_error'] = str(exc)
        error = dict(passed=False, reason=str(exc), blocking=False)
        save(AUTO/'attribution_error.json', error)
        if not dest.exists():
            with dest.open('x') as f:
                json.dump(error, f)
    stage('attribution_checked', publish=True)


def validation_tests():
    path = AUTO/'val_probe'
    if not (path/'v1_probe.json').is_file():
        execute('v1_probe', ['bash', SHELL, 'cpu-v1', '-m', 'env.e2e.v4a_val', '--probe'])
    v1 = read(path/'v1_probe.json')
    assert v1['passed'] and v1['slices']['all']['n'] == 18179 and v1['sha256'] == sha(path/'v4.npz')
    if not (path/'v2_probe.json').is_file():
        execute('v2_probe', ['bash', SHELL, 'cpu-v2', '-m', 'env.e2e.v4a_epdms', '--probe'])
    v2 = read(path/'v2_probe.json')
    assert v2['passed'] and v2['coverage'] == 18179 and v2['logs'] == 214 and v2['pairs'] == 1
    assert v2['entry'] == sha('env/e2e/v4a_epdms.py')
    stage('val_verified', val_pdms_v4=v1['val_score'], v2_val_tokens=v2['coverage'])


def ddp(kind, mode):
    name = kind+'_'+SUFFIX[mode] if kind == 'gate' else 'train'
    exclusive = bool(STATE.get('manual_override'))
    manifest = 'train_sources.json' if exclusive else 'sources.json'
    if exclusive and (kind != 'train' or mode != A):
        raise RuntimeError('The manual approval covers only frozen training')
    if protected() != read(AUTO/'protected.json') or sources() != read(AUTO/manifest):
        raise RuntimeError('Protected data or source drift')
    if kind == 'train':
        check_selection(mode)
        if root(mode).exists() or evaluation(mode).exists():
            raise FileExistsError(f'Refusing to overwrite {mode} training or validation')
    elif gate(mode).exists():
        raise FileExistsError(f'Refusing to overwrite {gate(mode)}')
    preflight(kind+'_'+SUFFIX[mode], mode, exclusive=exclusive)
    execute(name, PPU+TORCHRUN+['-m', 'env.e2e.v4a_train', '--stage', kind, '--mode', mode],
            mode if kind == 'train' else None)


def promote():
    for mode in (A, B):
        ddp('gate', mode)
        result = evidence(mode)
        STATE['gates'].append(result)
        selected = mode if result['action'] == 'train' else None
        save(AUTO/'decision.json', dict(gates=STATE['gates'], selected=selected))
        stage('gate_decided', publish=True, selected=selected, verdict=result)
        if selected:
            check_selection(selected)
            return selected
        if result['action'] != 'try_stage4' or mode != A:
            raise RuntimeError(f"{mode} 门禁未通过条件 {result['failed']}，未启动正式训练")
    raise RuntimeError('No passing mode')


def export_csv(mode):
    out = evaluation(mode)/'best/epdms'
    data = read(out/'comparison.json')
    assert data['frames'] == 18179 and data['logs'] == 214 and data['mode'] == mode
    content = io.StringIO()
    csv_out = csv.writer(content)
    csv_out.writerow(['model', 'epoch', 'speed_mps', 'n', 'PDMS', 'EPDMS', 'PDMS_zero', 'EPDMS_zero',
                      'NC', 'DAC', 'TTC', 'Comfort', 'EP', 'DDC'])
    for model, stats in data['table'].items():
        epoch = 8 if model == 'V4' else data['best']['epoch']
        for band, row in stats['speeds'].items():
            extra = [stats['v1'][k] for k in ('NC', 'DAC', 'TTC', 'Comfort', 'EP', 'DDC')] if band == 'all' else ['']*6
            csv_out.writerow([model, epoch, band, row['n'], row['pdms'], row['epdms'],
                              row['pdms_zero'], row['epdms_zero'], *extra])
    write(out/'comparison.csv', content.getvalue())


def reviewed_start():
    if any(path.exists() for path in (gate(B), root(A), root(B), evaluation(A), evaluation(B))):
        raise FileExistsError('Refusing to overwrite existing training, evaluation or Stage 4')
    if (read(STOP/'failure.json')['train_started'] or (AUTO/'gate_frozen.exit').read_text().strip() != '0'
            or read(STOP/'state.json')['stage'] != 'failed'):
        raise RuntimeError('Invalid original stop evidence')
    code = sources()
    verify_training_code(code)
    save(AUTO/'train_sources.json', code)
    decision = record_review()
    # Retain the original terminal records in their archive, without exposing
    # an obsolete exit code or failure as the state of the new active job.
    for name in ('pipeline.exit', 'failure.json'):
        path = AUTO/name
        if path.exists():
            if sha(path) != sha(STOP/name):
                raise RuntimeError('Unexpected previous run state')
            path.replace(STOP/name)
    stage('reviewed_frozen', publish=True, **decision, backend='nccl')
    units()
    validation_tests()
    return A


def main(reviewed=False):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise RuntimeError('Use the guarded pipeline shell with assertions enabled')
    if os.fstat(9).st_ino != (WORK/'launch.lock').stat().st_ino:
        raise RuntimeError('Missing V4-A launch lock')
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not reviewed and (AUTO/'state.json').exists():
        raise FileExistsError('Existing run state')
    if reviewed and (read(AUTO/'state.json')['stage'] != 'failed' or (AUTO/'train.pid').exists()):
        raise FileExistsError('Reviewed launch requires the original stopped pipeline')
    write(AUTO/'pipeline.pid', str(os.getpid())+'\n')
    rc = 1
    try:
        if reviewed:
            mode = reviewed_start()
        else:
            stage('initializing')
            save(AUTO/'protected.json', protected())
            save(AUTO/'sources.json', sources())
            units()
            diagnostic()
            validation_tests()
            mode = promote()
        ddp('train', mode)
        assert read(root(mode)/'train/completed.json')['full_replay_equal']
        execute('final_v2', ['bash', SHELL, 'cpu-v2', '-m', 'env.e2e.v4a_epdms', '--mode', mode])
        export_csv(mode)
        check_selection(mode)
        stage('complete', publish=True, finished=time.time())
        rc = 0
    except BaseException as exc:
        traceback.print_exc()
        failure = dict(stage=STATE['stage'], reason=str(exc), failed_at=time.time(), gates=STATE['gates'],
                       selected=STATE['selected'], train_started=(AUTO/'train.pid').exists())
        save(AUTO/'failure.json', failure)
        stage('failed', publish=True, reason=str(exc), failed_at=failure['failed_at'])
    finally:
        write(AUTO/'pipeline.exit', str(rc)+'\n')
        fcntl.flock(9, fcntl.LOCK_UN)
    return rc


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--reviewed-frozen']):
        raise SystemExit('Expected no arguments or --reviewed-frozen')
    sys.exit(main(reviewed=bool(sys.argv[1:])))
