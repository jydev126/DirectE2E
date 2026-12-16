"""Local companion for one remote pipeline. Mirror only its report fragments and small results."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from env.e2e.v4a_policy import AUTO, evaluation, read, root, save, write
from env.e2e.v4a_report import END, START, publish

# Only read this project's run. Never upload local documents or replace unrelated sections.
REMOTE = '''
import json
from env.e2e.v4a_policy import AUTO, read, evaluation, root
state = read(AUTO/'state.json')
assert state['pid'] == int(__import__('sys').argv[1])
data = dict(snapshot=read(AUTO/'snapshot.json'), state=state)
if state['stage'] == 'complete':
    out = evaluation(state['selected'])/'best/epdms'
    data.update(comparison=read(out/'comparison.json'), csv=(out/'comparison.csv').read_text(),
                curve=read(root(state['selected'])/'train/curve.json'))
if state['stage'] == 'failed':
    data['failure'] = read(AUTO/'failure.json')
print(json.dumps(data))
'''


def apply(data, expected_pid):
    state, snapshot = data['state'], data['snapshot']
    if state['pid'] != expected_pid or any(marker in snapshot[k] for marker in (START, END) for k in ('report', 'status')):
        raise ValueError('Wrong experiment or invalid section')
    if snapshot['stage'] == 'complete':
        mode = state['selected']
        out = evaluation(mode)/'best/epdms'
        save(out/'comparison.json', data['comparison'])
        write(out/'comparison.csv', data['csv'])
        save(root(mode)/'train/curve.json', data['curve'])
    if 'failure' in data:
        save(AUTO/'failure.json', data['failure'])
    publish(snapshot)
    save(AUTO/'snapshot.json', snapshot)
    save(AUTO/'state.json', state)
    print(snapshot['updated'], state['stage'], 'published', snapshot['stage'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    AUTO.mkdir(exist_ok=True, parents=True)
    cmd = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-p', str(args.port),
           '--', args.host, 'cd /ada/yjy/DirectE2E && python3 -B -c '+shlex.quote(REMOTE)+' '+str(args.pid)]
    with (AUTO/'mirror.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(AUTO/'mirror.pid', str(os.getpid())+'\n')
        last = None
        while True:
            try:
                data = json.loads(subprocess.check_output(cmd, timeout=90))
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
                if not args.follow or getattr(e, 'returncode', 255) != 255:
                    raise
                print('Connection unavailable. Retrying while the local companion is running.', flush=True)
            else:
                stamp = (data['state']['updated'], data['snapshot']['updated'])
                if stamp != last:
                    apply(data, args.pid)
                    last = stamp
                if data['snapshot']['stage'] in ('complete', 'failed') or not args.follow:
                    return
            time.sleep(300)


if __name__ == '__main__':
    main()
