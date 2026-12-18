"""Local, restartable artifact delivery. The manifest is the commit point."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .watch import digest, dump, lock, load

REMOTE = '/ada/yjy/DirectE2E/work_dirs/e2e/navsim_v4l_navcart'
LOCAL = Path('onnx/models/V4L-Navcart')
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20',
       '-o','ServerAliveCountMax=3','5090']


def fetch(remote,stream):
    subprocess.run([*SSH,'cat '+remote],stdout=stream,timeout=2400,check=True)


def transfer(folder,name,sha,source,download=fetch):
    dest = folder/name
    tmp = folder/(name+'.partial')
    if dest.exists():
        if digest(dest)==sha:
            return
        raise ValueError('existing file has different identity: '+str(dest))
    with tmp.open('wb') as f:
        download(source,f)
        f.flush()
        os.fsync(f.fileno())
    if digest(tmp)!=sha:
        raise IOError('incomplete transfer '+name)
    tmp.replace(dest)


def sync(kind):
    assert kind in ('preview','best')
    folder = LOCAL/kind
    folder.mkdir(parents=True,exist_ok=True)
    remote = REMOTE+'/onnx/'+kind+'/'
    raw = subprocess.check_output([*SSH,'if test -f '+remote+'manifest.json; then cat '+remote+'manifest.json; fi'],timeout=90)
    if not raw:
        return False
    meta = json.loads(raw)
    name = 'V4L-Navcart_'+kind+'.onnx'
    assert meta['validation_passed'] and meta['model']=='V4L-Navcart'
    assert set(meta['files'])=={name,'io_spec.json','validation.json'}
    assert meta['graph']['sha256']==meta['files'][name]
    if kind=='best':
        assert len(meta['weights']['checkpoint_sha256'])==64
    marker = folder/'manifest.json'
    if marker.exists() and meta!=load(marker):
        raise ValueError('release conflict')
    for key,sha in meta['files'].items():
        transfer(folder,key,sha,remote+key)
    tmp = folder/'manifest.json.partial'
    tmp.write_bytes(raw)
    assert digest(tmp)==hashlib.sha256(raw).hexdigest()
    tmp.replace(marker)
    print(time.ctime(),'verified',kind,meta['files'][name],flush=True)
    return True


def main():
    guard = lock(LOCAL/'pull.lock')
    dump(LOCAL/'pid.json',dict(pid=os.getpid(),pgid=os.getpgrp()))
    for kind in ['preview','best','summary']:
        failures = 0
        while True:
            if (LOCAL/'STOP').exists():
                return
            try:
                if kind=='summary':
                    src = REMOTE+'/auto/'
                    raw = subprocess.check_output([*SSH,'if test -f '+src+'complete.json; then cat '+src+'complete.json; fi'],timeout=90)
                    if raw:
                        for name in ('summary.json','report.md'):
                            transfer(LOCAL,name,json.loads(raw)[name],src+name)
                        break
                elif sync(kind):
                    break
                failures = 0
                time.sleep(30 if kind=='preview' else 180)
            except (subprocess.SubprocessError,OSError) as exc:
                failures += 1
                print(time.ctime(),kind,repr(exc),flush=True)
                if failures>=96:
                    raise
                time.sleep(min(900,15*2**min(failures,6)))


if __name__=='__main__':
    main()
