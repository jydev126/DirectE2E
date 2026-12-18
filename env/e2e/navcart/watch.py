"""Adopt only the verified V4-L torchrun. Never signal a group or a worker."""
import fcntl
import hashlib
import json
import math
import os
import signal
import socket
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path('work_dirs/e2e/navsim_v4l')
TRAIN = ROOT / 'train'
AUTO = Path('work_dirs/e2e/navsim_v4l_navcart/auto')
CFG = Path('configs/e2e/navsim_v4l.json')
HOST = '5090-ada-3-68bffd6cb5-vk5vq'
PARENT, TORCH = 2750477, 2756040


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open('a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        f.close()
        raise
    return f


def decisions(rows, schedule):
    if not rows or [r['epoch'] for r in rows] != schedule[:len(rows)]:
        raise ValueError('missing or unexpected validation epoch')
    history = []
    declines = 0
    first_stop = None
    best = None
    for r in rows:
        score = r['pdms']
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('invalid EMA val PDMS')
        prev = history[-1] if history else None
        adjacent = prev and r['epoch'] == prev['epoch'] + 1
        declines = declines + 1 if adjacent and score < prev['pdms'] else 0
        if best is None or score > best['pdms']:
            best = r
        if declines == 2 and first_stop is None:
            first_stop = r['epoch']
        history.append(dict(r, declines=declines, best_epoch=best['epoch']))
    return dict(history=history, trigger=first_stop, best=best, last=rows[-1])


def verify(cfg, cache):
    train = Path(cfg['work_dir'])/'train'
    result = decisions(load(train/'curve.json'), cfg['val_epochs'])
    for r in result['history']:
        e = r['epoch']
        ck = train/f'epoch_{e}.pth'
        val = Path(cfg['eval_dir'])/f'epoch_{e}'
        metrics = load(val/'metrics.json')
        assert r['step'] == e*2660 and metrics['slices']['all']['n'] == 18179
        assert metrics['val_score'] == r['pdms']
        assert metrics['checkpoint_sha256'] == r['checkpoint_sha256']
        for file, expected in [(ck,r['checkpoint_sha256']), (val/'scores.npz',metrics['scores_sha256'])]:
            st = file.stat()
            key = file, st.st_mtime_ns, st.st_size
            if key not in cache:
                with zipfile.ZipFile(file) as z:
                    assert z.namelist()
                cache[key] = digest(file)
            assert cache[key] == expected, file
    assert load(train/'best.json') == result['best']
    assert (train/'best.pth').samefile(train/f"epoch_{result['best']['epoch']}.pth")
    return result


def identify():
    assert socket.gethostname() == HOST and int((ROOT/'run.pid').read_text()) == PARENT
    for pid, start, args in [(PARENT,62414838,['bash','env/e2e/v4l_run.sh']),
                             (TORCH,62438412,['--nproc_per_node=8','-m','env.e2e.v4l_train'])]:
        proc = Path('/proc')/str(pid)
        stat = (proc/'stat').read_text().split()
        assert proc.stat().st_uid == os.getuid() and (proc/'cwd').resolve() == Path.cwd()
        assert int(stat[21]) == start and int(stat[4]) == 2750474
        cmd = (proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
        assert cmd[-len(args):] == args
        if pid == TORCH:
            assert int(stat[3]) == PARENT and cmd[1] == str(Path.cwd()/'.venv-5090/bin/torchrun')


def monitor():
    with lock(AUTO/'watch.lock'):
        watch_epochs()


def watch_epochs():
    cfg = load(CFG)
    assert cfg == load(TRAIN/'config.json') and __debug__
    marker = AUTO/'signal.json'
    cache = {}
    previous = None
    while True:
        for i in range(4):
            try:
                status = verify(cfg, cache)
                break
            except (OSError, ValueError, AssertionError, zipfile.BadZipFile):
                if i == 3:
                    raise
                time.sleep(3)
        e = status['last']['epoch']
        if e != previous:
            print(time.ctime(), status, flush=True)
            previous = e
        if (ROOT/'run.exit').exists():
            rc = int((ROOT/'run.exit').read_text())
            if rc == 0 and e == cfg['epochs']:
                reason = 'max_epochs'
            elif rc in (1, 143) and marker.exists() and load(marker)['last'] == status['last']:
                assert not Path(f'/proc/{TORCH}').exists()
                log = (TRAIN/'run.log').read_text()
                assert 'SignalException' in log and f'Process {TORCH} got signal: 15' in log
                reason = load(marker)['reason']
            else:
                raise RuntimeError(f'unexpected V4-L exit={rc} at epoch {e}')
            dump(AUTO/'adopted.json', dict(status, reason=reason, exit=rc, end=time.time()))
            return
        if not marker.exists() and e < cfg['epochs']:
            if (ROOT/'run.exit').exists():
                continue
            identify()
            stop = (AUTO/'STOP').exists()
            if status['trigger'] or stop:
                # Trigger only between an atomic validation commit and next checkpoint.
                if not list(TRAIN.glob('*.tmp')) and not (TRAIN/f'epoch_{e+1}.pth').exists():
                    with open(TRAIN/'run.log') as f:
                        log = f.read()
                    if f'[V4-L val ep{e}]' in log:
                        fd = os.pidfd_open(TORCH)
                        try:
                            identify()
                            assert not list(TRAIN.glob('*.tmp')) and not (TRAIN/f'epoch_{e+1}.pth').exists()
                            dump(marker,dict(status, pid=TORCH, time=time.time(),
                                             reason='two_declines' if status['trigger'] else 'manual'))
                            signal.pidfd_send_signal(fd,signal.SIGTERM)
                        finally:
                            os.close(fd)
        dump(AUTO/'watch.json',dict(status, pid=os.getpid(), pgid=os.getpgrp(), checked=time.time()))
        time.sleep(12)


if __name__ == '__main__':
    try:
        monitor()
    except BlockingIOError:
        raise SystemExit('watch already active')
    except Exception:
        dump(AUTO/'watch_error.json',dict(error=traceback.format_exc(),time=time.time()))
        raise
