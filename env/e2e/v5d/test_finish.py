"""V5-D admission tests. All fixtures are separate from live artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from env.e2e.listwise_cache import atomic_json, digest
from env.e2e.v5d.finish import admitted, check_stop


class Admission(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir='temp')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.train = self.root/'train'
        self.train.mkdir()
        self.request = dict(decision='user_early_stop_for_evaluation', reason='plateau',
                            last_validated_epoch=2, stopped_step=5325, launcher_pid=123,
                            best_epoch=1, best_sha256='a'*64, last_sha256='b'*64)
        self.curve = [dict(epoch=i, val_score=1.-.01*i) for i in (1, 2)]
        for name in ('best.ckpt', 'last.ckpt', 'release.json'):
            (self.train/name).touch()

    def record(self, reason):
        atomic_json(self.train/'curve.json', self.curve)
        atomic_json(self.train/'completed.json', dict(reason=reason, curve=self.curve, best=self.curve[0],
                    sha256='a'*64, last_sha256='b'*64, stop=self.request))
        atomic_json(self.root/'best.json', dict(completion=digest(self.train/'completed.json'),
                    checkpoint='a'*64, release=digest(self.train/'release.json'), epoch=1, score=.99))

    def test_only_explicit_stop(self):
        self.assertFalse(admitted(self.train, self.root))
        self.record('user_early_stop')
        self.assertFalse(admitted(self.train, self.root))
        atomic_json(self.train/'early_stop.json', self.request)
        self.assertTrue(admitted(self.train, self.root))
        for key, wrong in [('decision', 'abandon'), ('decision', 'crash'), ('reason', ''),
                           ('stopped_step', 7980), ('last_validated_epoch', 1),
                           ('best_epoch', 2), ('launcher_pid', 0), ('best_sha256', '')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_stop(dict(self.request, **{key: wrong}), self.curve, 12)
        for reason in ('abandoned', 'crash', 'epoch_limit'):
            self.record(reason)
            self.assertFalse(admitted(self.train, self.root))

    def test_drift(self):
        self.record('user_early_stop')
        atomic_json(self.train/'early_stop.json', dict(self.request, launcher_pid=124))
        self.assertFalse(admitted(self.train, self.root))
        atomic_json(self.train/'early_stop.json', self.request)
        atomic_json(self.train/'completed.json', {})
        self.assertFalse(admitted(self.train, self.root))

    def test_full_length(self):
        self.curve.extend(dict(epoch=i, val_score=.9) for i in range(3, 13))
        self.record('epoch_limit')
        (self.root/'train.exit').write_text('1')
        self.assertFalse(admitted(self.train, self.root))
        (self.root/'train.exit').write_text('0')
        self.assertTrue(admitted(self.train, self.root))
        (self.train/'best.ckpt').unlink()
        self.assertFalse(admitted(self.train, self.root))
