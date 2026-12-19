"""Exercise sharing and atomic SQLite publication without importing Torch or a devkit."""
import contextlib
import io
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from env import shared_permissions as share
from env.navsim import build_index as index


class SharedPermissionsTest(unittest.TestCase):
    def setUp(self):
        Path('temp').mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir='temp')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        # PolarFS keeps an explicit setgid chmod only for the effective group.
        self.gid = os.getegid()
        if self.root.stat().st_gid != self.gid:
            os.chown(self.root, -1, self.gid)

    def test_shared_tree(self):
        for name in ['private', '.venv-5090', 'v2packages', 'ppu_runtime', 'experiment']:
            (self.root / name).mkdir()
            (self.root / name).chmod(0o700)
        (self.root / 'link').symlink_to(self.root / 'private')
        db = self.root / 'experiment' / 'db'
        db.write_bytes(b'original')
        db.chmod(0o600)
        with patch.multiple(share, ROOT=self.root, OWNERS={os.geteuid()}, GROUP=self.gid), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(share.scan(False, 2)[f'pending_{os.geteuid()}'], 0)
            self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
            self.assertEqual(share.scan(True, 2)['errors'], 0)
            self.assertEqual(share.scan(True, 2)['changed'], 0)
        self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o660)
        self.assertEqual(stat.S_IMODE(db.parent.stat().st_mode), 0o2770)
        self.assertEqual(db.read_bytes(), b'original')
        for name in ['private', '.venv-5090', 'v2packages', 'ppu_runtime']:
            self.assertEqual(stat.S_IMODE((self.root / name).stat().st_mode), 0o700)

    def test_modes(self):
        for before, after in [(0o400, 0o440), (0o444, 0o444), (0o600, 0o660),
                              (0o644, 0o664), (0o755, 0o775)]:
            self.assertEqual(share.shared_mode(stat.S_IFREG | before), after)

    def test_external_hardlink(self):
        hidden = self.root / 'private'
        hidden.mkdir()
        original = hidden / 'item'
        original.touch(mode=0o600)
        os.link(original, self.root / 'alias')
        with patch.multiple(share, ROOT=self.root, GROUP=self.gid, OWNERS={os.geteuid()}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(share.scan(True, 2)['linked'], 1)
        self.assertEqual(stat.S_IMODE(original.stat().st_mode), 0o600)

    def publish(self, path, builder):
        self.root.chmod(0o770)
        group = SimpleNamespace(gr_gid=self.gid, gr_mem=['yjy'])
        with patch.object(index, 'GROUP', self.gid), patch.object(index.grp, 'getgrnam', return_value=group), \
                patch.dict(sys.modules, {'env.navsim.data': SimpleNamespace(build_index=builder)}):
            index.build_index(path, self.root)

    def test_publish_private_database(self):
        path = self.root / 'navtrain.sqlite'

        def builder(stage, _):
            self.assertFalse(path.exists())
            stage.touch(mode=0o600)
            with contextlib.closing(sqlite3.connect(stage)) as db:
                db.execute('CREATE TABLE scenes(token TEXT)')

        self.publish(path, builder)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o660)
        self.assertEqual(path.stat().st_gid, self.gid)
        with self.assertRaises(FileExistsError):
            self.publish(path, builder)
        with contextlib.closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM scenes').fetchone(), (0,))

    def test_failed_build_stays_private(self):
        path = self.root / 'navtrain.sqlite'

        def builder(stage, _):
            stage.write_bytes(b'partial')
            raise ValueError('incomplete split')

        with self.assertRaisesRegex(ValueError, 'incomplete split'):
            self.publish(path, builder)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_concurrent_publication(self):
        path = self.root / 'navtrain.sqlite'

        def builder(stage, _):
            stage.write_bytes(b'loser')
            path.write_bytes(b'winner')

        with self.assertRaises(FileExistsError):
            self.publish(path, builder)
        self.assertEqual(path.read_bytes(), b'winner')
        self.assertEqual(list(self.root.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
