"""Explicitly close a user-stopped V5-D run. Never called by a watcher or exit trap."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re

from env.e2e.listwise_cache import digest, immutable_json, read

WORK = Path('work_dirs/e2e/navsim_v5d_surf_field')
TRAIN = WORK/'train'
REQUEST = TRAIN/'early_stop.json'


def check_stop(request, curve, limit):
    if (request.get('decision') != 'user_early_stop_for_evaluation'
            or not request.get('reason', '').strip() or not 0 < len(curve) < limit
            or any(type(request.get(field)) is not int or request[field] <= 0
                   for field in ('launcher_pid', 'stopped_step', 'best_epoch', 'last_validated_epoch'))
            or any(not re.fullmatch('[0-9a-f]{64}', request.get(k, ''))
                   for k in ('best_sha256', 'last_sha256'))
            or request['last_validated_epoch'] != len(curve)
            or not len(curve)*2660 <= request['stopped_step'] < (len(curve)+1)*2660
            or request['best_epoch'] != max(curve, key=lambda x: x['val_score'])['epoch']):
        raise ValueError('Not an explicitly finalized validation-based early stop')


def admitted(train, root):
    """Cheap discovery check. Only the full checkpoint verifier can publish the lock."""
    try:
        lock = read(root/'best.json')
        result = read(train/'completed.json')
        curve = result['curve']
        limit = read('configs/e2e/navsim_v5d_surf_field.json')['epochs']
        if result['reason'] == 'user_early_stop':
            request = read(train/'early_stop.json')
            check_stop(request, curve, limit)
            if (result['stop'] != request or result['sha256'] != request['best_sha256']
                    or result['last_sha256'] != request['last_sha256']):
                return False
        elif (result['reason'] != 'epoch_limit' or len(curve) != limit
              or (train.parent/'train.exit').read_text().strip() != '0'):
            return False
        best = max(curve, key=lambda row: row['val_score'])
        return (lock['completion'] == digest(train/'completed.json')
                and lock['release'] == digest(train/'release.json')
                and lock['checkpoint'] == result['sha256'] and best == result['best']
                and lock['epoch'] == best['epoch'] and lock['score'] == best['val_score']
                and (train/'best.ckpt').is_file() and (train/'last.ckpt').is_file()
                and curve == read(train/'curve.json'))
    except (OSError, KeyError, AttributeError, ValueError, TypeError):
        return False


def inspect_stop(request, cfg):
    import torch
    from env.e2e.v5c_val import update_curve
    curve = read(TRAIN/'curve.json')
    check_stop(request, curve, cfg['epochs'])
    for name in ('train', 'stage2', 'chain'):
        if (WORK/f'{name}.exit').read_text().strip() != '1':
            raise ValueError('Expected a terminated training chain')
    signal = f"SignalException: Process {request['launcher_pid']} got signal: 15"
    if not (WORK/'train.log').read_text().rstrip().endswith(signal):
        raise ValueError('Stop does not match recorded launcher termination')
    steps = 0
    with (TRAIN/'iterations.jsonl').open() as stream:
        for steps, line in enumerate(stream, 1):
            r = json.loads(line)
            if (r['step'] != steps or r['epoch'] != (steps-1)//2660+1 or not r['finite']
                    or not all(math.isfinite(x) for x in r.values())):
                raise ValueError(f'Invalid training record at {steps}')
    if steps != request['stopped_step']:
        raise ValueError('Training history changed')
    verified = []
    for i, row in enumerate(curve, 1):
        folder = TRAIN/'val'/f'epoch_{i}'
        if (row['slices']['all']['n'] != 18179 or row['val_score'] != row['metrics']['PDMS']
                or row != dict(epoch=i, step=i*2660, **read(folder/'metrics.json'))
                or digest(folder/'scores.npz') != row['scores_sha256']
                or [digest(folder/f'rank_{r}.npz') for r in range(4)] != row['candidates_sha256']):
            raise ValueError(f'Incomplete or inconsistent val epoch {i}')
        update_curve(verified, row)
    best = max(verified, key=lambda r: r['val_score'])
    for name, row in [('best', best), ('last', verified[-1])]:
        file = TRAIN/f'{name}.ckpt'
        state = torch.load(file, map_location='cpu', weights_only=False)
        if (state['config'] != cfg or state['release'] != read(TRAIN/'release.json')
                or any(state[k] != row[k] for k in ('epoch', 'step', 'val_score'))
                or not state['ema'] or digest(file) != request[name+'_sha256']):
            raise ValueError(f'Checkpoint mismatch: {name}')
    if state['curve'] != verified or state['best_sha256'] != request['best_sha256']:
        raise ValueError('Best EMA differs from the last complete validation record')
    return dict(reason='user_early_stop', best=best, curve=verified,
                best_checkpoint=str((TRAIN/'best.ckpt').resolve()), sha256=request['best_sha256'],
                last_sha256=request['last_sha256'], validation_sha256=digest('env/e2e/v5c_val.py'),
                stop=request, iterations_sha256=digest(TRAIN/'iterations.jsonl'),
                release_sha256=digest(TRAIN/'release.json'), train_log_sha256=digest(WORK/'train.log'))


def verify_release():
    from env.e2e.v5d_train import require_gate, release
    require_gate()
    if release(full=True) != read(TRAIN/'release.json'):
        raise ValueError('Training release mismatch')


if __name__ == '__main__':
    from env.e2e.v5d_common import config
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decision', required=True, choices=['user_early_stop_for_evaluation'])
    p.add_argument('--reason', required=True)
    for name in ('launcher-pid', 'stopped-step', 'last-validated-epoch', 'best-epoch'):
        p.add_argument('--'+name, type=int, required=True)
    for name in ('best-sha256', 'last-sha256'):
        p.add_argument('--'+name, required=True)
    request = vars(p.parse_args())
    with (WORK/'launch.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_release()
        result = inspect_stop(request, config())
        immutable_json(REQUEST, request)
        immutable_json(TRAIN/'completed.json', result)
        print(result['reason'], result['best']['epoch'], result['sha256'])
