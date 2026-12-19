import hashlib
import json
from pathlib import Path

ROOT = Path('work_dirs/navsim/v4.1/gt')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2)+'\n')
    temp.replace(path)
