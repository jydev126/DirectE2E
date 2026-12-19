"""Audit shared DirectE2E metadata. Apply as each owner with sg yjy_shared, never as root."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import grp
import os
from pathlib import Path
import pwd
import queue
import stat
import threading


ROOT = Path('/ada/yjy/DirectE2E')
OWNERS = {1002, 1004}
GROUP = 2000
# No runtime environments, sockets, credentials, SDK copies or links to external data.
LOCAL_PATHS = {
    'tmp', 'memory/private', 'onnx/ort', 'temp/cuda5090', 'temp/v5a',
    'work_dirs/cuda5090', 'work_dirs/tensorboard', 'work_dirs/val_replay/navsim_compat',
    'work_dirs/val_replay/depth_gtrs_compat',
}
LOCAL_NAMES = {
    '.cache', '.venv', '.venv-5090', 'venv', 'site-packages', '__pycache__', '.pytest_cache',
    '.mypy_cache', 'node_modules', 'conda-meta', 'runtime', 'vendor', '.pccl', '.config', '.ssh', '.env',
    '.aws', '.codex', '.agents', '.gnupg', '.netrc', '.git-credentials', '.npmrc', '.pypirc',
    'authorized_keys', 'private', 'secrets', '.secrets', '.gitconfig', '.git-credential',
}


def excluded(path, name):
    name = name.lower()
    return (path in LOCAL_PATHS or name in LOCAL_NAMES or (name == '.git' and '/' in path)
            or name.startswith(('bashrc.before-', '.env.', 'pymp-', 'torchelastic_', '.nfs',
                                'id_rsa', 'id_ed25519', 'id_ecdsa', '.navtrain-', '.venv-', 'venv-'))
            or name.endswith(('packages', '_runtime', '-runtime', '.dist-info', '.egg-info', '.so',
                              '.pyc', '.pem', '.key', '.pfx', '.p12', '.sock', '.lock', '.pid',
                              '-shm', '-wal', '-journal'))
            or any(word in name for word in ('.so.', 'password', 'credential', 'secret')))


def shared_mode(mode):
    # Copy u -> g exactly, preserving executable bits, read-only files and other permissions.
    return ((stat.S_IMODE(mode) & ~0o070) | ((mode & 0o700) >> 3)
            | (stat.S_ISGID if stat.S_ISDIR(mode) else 0))


def reconcile(fd, before):
    current = os.fstat(fd)
    if (not os.path.samestat(before, current) or current.st_uid != os.geteuid()
            or current.st_mode != before.st_mode or current.st_gid != before.st_gid
            or (stat.S_ISREG(current.st_mode) and current.st_nlink != 1)):
        raise OSError('Changed during scan')
    mode = shared_mode(current.st_mode)
    if current.st_gid != GROUP:
        os.fchown(fd, -1, GROUP)
    if stat.S_IMODE(current.st_mode) != mode or stat.S_ISDIR(current.st_mode):
        os.fchmod(fd, mode)
    after = os.fstat(fd)
    if after.st_gid != GROUP or stat.S_IMODE(after.st_mode) != mode:
        raise OSError('Shared group or mode did not persist')


def scan(apply, jobs):
    device = ROOT.stat().st_dev
    pending = queue.LifoQueue()
    pending.put(('.', ROOT.stat()))
    counts = [Counter() for _ in range(jobs)]
    uid = os.geteuid()

    def check(path, info, totals, fd, name=None):
        mode = info.st_mode
        if (info.st_uid not in OWNERS or info.st_gid not in OWNERS | {GROUP}
                or info.st_dev != device or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode))
                or mode & (0o5000 if stat.S_ISDIR(mode) else 0o7000)):
            totals['skipped'] += 1
            return False
        totals['dirs' if stat.S_ISDIR(mode) else 'files'] += 1
        if info.st_gid == GROUP and stat.S_IMODE(mode) == shared_mode(mode):
            return True
        if stat.S_ISREG(mode) and info.st_nlink != 1:
            totals['linked'] += 1
            if totals['linked'] <= 1:
                print('multi-link', path, flush=True)
            return False
        if not apply or info.st_uid != uid:
            totals[f'pending_{info.st_uid}'] += 1
            if not apply and totals[f'pending_{info.st_uid}'] == 1:
                print('pending', info.st_uid, path, flush=True)
            return True
        if name is None:
            reconcile(fd, info)
        else:
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            try:
                reconcile(file_fd, info)
            finally:
                os.close(file_fd)
        totals['changed'] += 1
        return True

    def report(totals, path, error):
        if isinstance(error, FileNotFoundError):
            totals['vanished'] += 1
        else:
            totals['errors'] += 1
            if totals['errors'] <= 2:
                print(path, error, flush=True)

    def visit(path, info, totals):
        fd = os.open(ROOT / path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            current = os.fstat(fd)
            if not os.path.samestat(info, current):
                raise OSError('Directory changed during scan')
            if not check(path, current, totals, fd):
                return
            with os.scandir(fd) as entries:
                for entry in entries:
                    rel = entry.name if path == '.' else path + '/' + entry.name
                    if excluded(rel, entry.name):
                        totals['excluded'] += 1
                        continue
                    try:
                        child = entry.stat(follow_symlinks=False)
                        if child.st_dev != device or child.st_uid not in OWNERS:
                            totals['skipped'] += 1
                        elif stat.S_ISDIR(child.st_mode):
                            pending.put((rel, child))
                        else:
                            check(rel, child, totals, fd, entry.name)
                    except OSError as error:
                        report(totals, rel, error)
        finally:
            os.close(fd)

    def worker(totals):
        while True:
            item = pending.get()
            try:
                if item is None:
                    return
                path, info = item
                if not stop.is_set():
                    visit(path, info, totals)
            except Exception as error:
                if apply and info.st_uid != uid and isinstance(error, PermissionError):
                    totals['deferred'] += 1
                else:
                    report(totals, path, error)
            finally:
                pending.task_done()

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=jobs + 1) as pool:
        workers = [pool.submit(worker, totals) for totals in counts]
        finished = pool.submit(pending.join)
        try:
            while wait([finished], timeout=30).not_done:
                print(pending.qsize(), 'queued', sum((c.copy() for c in counts), Counter()), flush=True)
        finally:
            stop.set()
            finished.result()
            for _ in workers:
                pending.put(None)
            for task in workers:
                task.result()
    return sum(counts, Counter())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='change only files owned by this user')
    parser.add_argument('--jobs', metavar='1..48', type=int, default=12, choices=range(1, 49))
    args = parser.parse_args()
    group = grp.getgrnam('yjy_shared')
    if (Path.cwd() != ROOT or os.geteuid() not in OWNERS or pwd.getpwuid(os.geteuid()).pw_name != 'yjy'
            or group.gr_gid != GROUP or GROUP not in os.getgroups() or set(group.gr_mem) != {'yjy'}):
        parser.error('Run in the shared DirectE2E project as yjy with group yjy_shared')
    if args.apply and os.getegid() != GROUP:
        parser.error("Use sg yjy_shared -c '/usr/bin/python3 -IB env/shared_permissions.py --apply'")
    result = scan(args.apply, args.jobs)
    print('summary', result, flush=True)
    if result['errors'] or result['linked']:
        raise SystemExit(1)
    if not args.apply and any(result[f'pending_{uid}'] for uid in OWNERS):
        raise SystemExit(2)
