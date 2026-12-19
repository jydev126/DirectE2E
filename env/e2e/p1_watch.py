"""CPU-only validation and opt-in early stopping for an already running P1 job."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np

from env.e2e.navcart.watch import digest, dump, load, lock
from env.e2e.v5a_val import NAMES, score_one, val_records

CONFIG = Path('configs/e2e/navsim_v4p1.json')
P1 = load(CONFIG)
BASE = load(P1['base'])
ROOT = Path(P1['work_dir'])
TRAIN = ROOT / 'train'
OUT = Path(P1['eval_dir'])
WATCH = ROOT / 'watch'
SCHEDULE = BASE['val_epochs']


def decision(rows):
    if [r['epoch'] for r in rows] != SCHEDULE[:len(rows)]:
        raise ValueError('missing or unordered validation')
    drops = 0
    previous = None
    for row in rows:
        score = row['pdms']
        if row['frames'] != 18179 or not 0 <= score <= 1:
            raise ValueError('invalid full validation score')
        drops = drops + 1 if previous is not None and score < previous else 0
        previous = score
    return dict(declines=drops, stop=drops >= 2, best=max(rows, key=lambda r: r['pdms']) if rows else None)


def identify(pid, start):
    proc = Path('/proc') / str(pid)
    stat = (proc / 'stat').read_text().split()
    cmd = (proc / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    if (proc.stat().st_uid != os.getuid() or (proc / 'cwd').resolve() != Path.cwd()
            or int(stat[21]) != start or int(stat[3]) != int((ROOT / 'train.pid').read_text())
            or cmd[1:] != ['-m', 'torch.distributed.run', '--standalone', '--max_restarts=0',
                           '--nproc_per_node=4', '-m', 'env.e2e.v4p1_train', '--stage', 'train']):
        raise RuntimeError('P1 torchrun identity mismatch')


def predictions(root, records):
    meta = load(root / 'geometry.json')
    path = root / 'candidates.npz'
    if meta['frames'] != 18179 or digest(path) != meta['candidates_sha256']:
        raise ValueError('wrong candidate file')
    with np.load(path) as f:
        sel = f['selected']
        np.testing.assert_array_equal(f['index'], np.arange(18179))
        np.testing.assert_array_equal(f['tokens'], [r['token'] for r in records])
        np.testing.assert_array_equal(sel, f['score'].argmax(1))
        poses = f['poses'][np.arange(len(records)), sel]
    if poses.shape != (18179, 8, 3) or not np.isfinite(poses).all():
        raise ValueError('invalid selected poses')
    return sel, poses


def validate(ep, records):
    root = OUT / f'epoch_{ep}'
    meta = load(root / 'geometry.json')
    ck = TRAIN / f'epoch_{ep}.pth'
    if (meta['epoch'] != ep or meta['manifest_sha256'] != digest(Path(BASE['manifests'])/'val_manifest.json')
            or digest(ck) != meta['checkpoint_sha256']
            or load(ck.with_suffix('.json')) != dict(epoch=ep, step=2660*ep, sha256=meta['checkpoint_sha256'])):
        raise ValueError('checkpoint or manifest mismatch')
    sel, poses = predictions(root, records)
    scores = WATCH / f'epoch_{ep}.npz'
    record = scores.with_suffix('.json')
    if not record.exists():
        with ProcessPoolExecutor(max_workers=12) as pool:
            values = np.array(list(pool.map(score_one, zip(records, poses, strict=True), chunksize=8)))
        if values.shape != (18179, 7) or not np.isfinite(values).all():
            raise ValueError('invalid PDMS')
        with scores.with_suffix('.partial').open('wb') as stream:
            np.savez(stream, metrics=values, names=NAMES, tokens=[r['token'] for r in records], selected=sel,
                     candidates_sha256=meta['candidates_sha256'])
        scores.with_suffix('.partial').replace(scores)
        dump(record, dict(sha256=digest(scores)))
    if digest(scores) != load(record)['sha256']:
        raise ValueError('score file drift')
    with np.load(scores) as f:
        np.testing.assert_array_equal(f['tokens'], [r['token'] for r in records])
        np.testing.assert_array_equal(f['selected'], sel)
        np.testing.assert_array_equal(f['names'], NAMES)
        np.testing.assert_array_equal(f['candidates_sha256'].item(), meta['candidates_sha256'])
        m = f['metrics']
        if m.shape != (18179, 7) or not np.isfinite(m).all() or not ((m[:, -1]>=0) & (m[:, -1]<=1)).all():
            raise ValueError('incomplete validation')
        return dict(epoch=ep, frames=len(m), pdms=float(m[:, -1].mean()), checkpoint_sha256=meta['checkpoint_sha256'],
                    candidates_sha256=meta['candidates_sha256'], scores_sha256=load(record)['sha256'])


def monitor(args, records):
    rows = []
    rc = ROOT / 'train.exit'
    state = WATCH / 'state.json'
    marker = WATCH / 'signal.json'
    if marker.exists():
        raise RuntimeError('early stop already issued')
    release = load(TRAIN / 'release.json')
    if digest(CONFIG) != release['sources'][str(CONFIG)] or digest(P1['base']) != load(
            Path(BASE['work_dir'])/'gate_b/release.json')['config_sha256']:
        raise ValueError('configuration changed')
    def publish(phase, **kw):
        dump(state, dict(phase=phase, pid=os.getpid(), torchrun=args.pid, start=args.start, checked=time.time(),
                         schedule=SCHEDULE, history=rows, **decision(rows), **kw))

    for ep in SCHEDULE:
        while not (OUT / f'epoch_{ep}/geometry.json').is_file():
            if rc.exists():
                raise RuntimeError('training exited without full validation')
            identify(args.pid, args.start)
            publish('waiting', epoch=ep)
            time.sleep(20)
        publish('scoring', epoch=ep)
        rows.append(validate(ep, records))
        result = decision(rows)
        print(rows[-1], result, flush=True)
        dump(WATCH / 'best.json', result['best'])
        if result['stop'] and ep < BASE['epochs'] and not rc.exists():
            # Recheck persisted evidence before touching only this launcher.
            if [validate(r['epoch'], records) for r in rows] != rows:
                raise ValueError('validation changed')
            fd = os.pidfd_open(args.pid)
            try:
                identify(args.pid, args.start)
                if list(TRAIN.glob('*.partial')) or (TRAIN / f'epoch_{ep+1}.pth').exists():
                    raise RuntimeError('scoring overran the next checkpoint')
                dump(marker, dict(epoch=ep, history=rows, pid=args.pid, time=time.time(), **result))
                signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
            publish('stopping')
            for _ in range(120):
                if rc.exists():
                    break
                time.sleep(2)
            code = int(rc.read_text())
            if code not in (1, 143) or f'Process {args.pid} got signal: 15' not in (ROOT/'train.log').read_text():
                raise RuntimeError('unexpected launcher exit')
            dump(TRAIN/'early_stop.json', dict(reason='two_val_declines', history=rows, exit=code, **result))
            publish('early_stopped', exit=code)
            return
    for _ in range(60):
        if rc.exists():
            break
        time.sleep(2)
    if not (TRAIN/'completed.json').exists() or int(rc.read_text()) != 0:
        raise RuntimeError('unverified training completion')
    publish('max_epochs')


def check(records):
    def test(scores):
        return decision([dict(epoch=e, frames=18179, pdms=s) for e,s in zip(SCHEDULE, scores)])
    assert test([.9,.89,.88])['stop']
    assert not test([.9,.89,.89,.88])['stop']
    assert not test([.9,.89,.895,.88])['stop']
    assert test([.9,.89,.895,.88,.87])['best']['epoch'] == 2
    for invalid in ([dict(epoch=4, frames=18179, pdms=.9)], [dict(epoch=2, frames=1, pdms=.9)],
                    [dict(epoch=2, frames=18179, pdms=float('nan'))]):
        try:
            decision(invalid)
        except ValueError:
            continue
        raise AssertionError('accepted invalid row')
    root = Path(BASE['eval_dir']) / 'epoch_8'
    sel, poses = predictions(root, records)
    idx = np.linspace(0, len(records)-1, 8, dtype=int)
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = np.array(list(pool.map(score_one, [(records[i], poses[i]) for i in idx])))
    with np.load(root/'official.npz') as f:
        np.testing.assert_allclose(result, f['metrics'][idx, sel[idx]], atol=1e-5, rtol=0)
    print('PASS: strict declines, resets, invalid inputs, eight V4 official checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--start', required=True, type=int)
    parser.add_argument('--enable', action='store_true')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError('CPU only, assertions required')
    identify(args.pid, args.start)
    records = val_records(dict(BASE, v4_config=P1['base']))
    if args.enable:
        with lock(WATCH/'watch.lock'):
            try:
                monitor(args, records)
            except Exception:
                dump(WATCH/'error.json', dict(error=traceback.format_exc(), time=time.time()))
                raise
    else:
        check(records)
