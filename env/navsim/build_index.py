"""Build the shared NAVSIM index without changing the release-pinned dataset module."""
import argparse
import grp
import os
from pathlib import Path
import stat
import tempfile

from env.shared_permissions import GROUP


def build_index(path, data_root):
    """Keep the work private until the complete, group-writable database can be linked."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    group = grp.getgrnam('yjy_shared')
    gid = group.gr_gid
    if gid != GROUP or gid not in {os.getegid(), *os.getgroups()} or set(group.gr_mem) != {'yjy'}:
        raise PermissionError('Expected active yjy_shared group (GID 2000)')
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.stat()
    if parent.st_gid != gid or parent.st_mode & 0o070 != 0o070:
        raise PermissionError(f'{path.parent} needs rwx for yjy_shared to create SQLite journals')

    from env.navsim.data import build_index as build_private_index

    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.navtrain-') as tmp:
        stage = Path(tmp) / 'index.sqlite'
        build_private_index(stage, data_root)
        if stage.stat().st_gid != gid:
            os.chown(stage, -1, gid)
        stage.chmod(0o660)
        info = stage.stat()
        if info.st_gid != gid or stat.S_IMODE(info.st_mode) != 0o660:
            raise PermissionError('Failed to set yjy_shared 0660 on the new index')
        os.link(stage, path)  # Never replace an index published by a concurrent build.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=os.getenv('OPENSCENE_DATA_ROOT'))
    args = parser.parse_args()
    if args.data_root is None:
        parser.error('Set OPENSCENE_DATA_ROOT or pass --data-root')
    build_index(args.index, args.data_root)
