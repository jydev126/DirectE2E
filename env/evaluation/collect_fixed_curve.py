"""Collect a successful evaluation from an explicitly selected remote directory.

Repeated collection replaces the same artifacts. Project reports and memory are
not edited; those need interpretation of the actual experiment, not string insertion.
"""
import argparse
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True, help='SSH alias or user@host')
    parser.add_argument('--port', type=int, default=22)
    parser.add_argument('--remote-python', default='python3', help='Remote Python 3.12+ executable')
    parser.add_argument('--remote-dir', required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--figure', type=Path, help='Optional explicit destination for validation.png')
    args=parser.parse_args()
    remote=PurePosixPath(args.remote_dir)
    if not remote.is_absolute() or '..' in remote.parts or args.host.startswith('-'):
        parser.error('Use an absolute remote directory and a valid SSH target')
    ssh=['ssh','-p',str(args.port),'-o','BatchMode=yes','-o','ConnectTimeout=15',args.host]
    # Validate rank file hashes on the server before sending compact summaries.
    code='''import hashlib,json,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1])
assert json.loads((root/'exit_status.json').read_text())['exit_code']==0
summaries=json.loads((root/'summaries.json').read_text())
base=json.loads((root/'provenance.json').read_text())['identity']
names=['provenance.json','exit_status.json','summaries.json','epoch_val.csv','resolved_config.py']
for summary in summaries:
    label=summary['label']
    assert Path(label).name==label and label not in ('.','..')
    folder=root/label
    completed=json.loads((folder/'complete.json').read_text())
    identity=json.loads((folder/'provenance.json').read_text())['identity']
    assert all(identity[k]==v for k,v in base.items())
    assert completed['summary']==summary==json.loads((folder/'curve_summary.json').read_text())
    for name,sha in completed['artifacts'].items():
        assert Path(name).name==name
        with (folder/name).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    names.extend(label+'/'+n for n in ('complete.json','provenance.json','curve_summary.json'))
if (root/'validation.png').exists(): names.append('validation.png')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
    for name in names: archive.add(root/name,arcname=name)
'''
    command=shlex.quote(args.remote_python)+' -S -c '+shlex.quote(code)+' '+shlex.quote(str(remote))
    data=subprocess.run([*ssh,command],check=True,capture_output=True,timeout=180).stdout
    args.dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest) as directory:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(directory,filter='data')
        source=Path(directory)
        assert json.loads((source/'exit_status.json').read_text())['exit_code']==0
        for file in source.rglob('*'):
            if file.is_file():
                dest=args.dest/file.relative_to(source)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(file,dest)
        if args.figure:
            args.figure.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/'validation.png',args.figure)
    print('Collected verified evaluation:',args.dest)


if __name__=='__main__':
    main()
