"""CPU-only fault injection for adoption, atomic markers, resumption and delivery."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import subprocess
import sys
import zipfile
from . import watch as w, pipeline as p, pull


def rows(scores,start=7):
    return [dict(epoch=i,step=i*2660,pdms=x,checkpoint_sha256='a'*64)
            for i,x in enumerate(scores,start)]


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.auto = self.base/'auto'
        self.train = self.base/'train'
        self.cfg = self.base/'cfg'
        self.train.mkdir()
        self.auto.mkdir()
        self.c = dict(work_dir=str(self.base),eval_dir=str(self.base/'eval'),epochs=12,
                      val_epochs=list(range(7,13)))
        w.dump(self.cfg,self.c)
        w.dump(self.train/'config.json',self.c)
        for mod,kw in [(w,dict(AUTO=self.auto,ROOT=self.base,TRAIN=self.train,CFG=self.cfg)),
                       (p,dict(AUTO=self.auto,STATE=self.auto/'state.json',STOP=self.auto/'STOP',inputs=lambda:{}))]:
            mock = patch.multiple(mod,**kw)
            mock.start()
            self.addCleanup(mock.stop)

    def checkpoints(self,curve):
        for r in curve:
            name = "epoch_"+str(r['epoch'])
            ck = self.train/(name+'.pth')
            d = self.base/'eval'/name
            d.mkdir(parents=True)
            for path in [ck,d/'scores.npz']:
                with zipfile.ZipFile(path,'w') as f:
                    f.writestr('x',name)
            r['checkpoint_sha256'] = w.digest(ck)
            w.dump(d/'metrics.json',dict(val_score=r['pdms'],checkpoint_sha256=w.digest(ck),
                  scores_sha256=w.digest(d/'scores.npz'),slices={'all':{'n':18179}}))
        best = max(curve,key=lambda r:r['pdms'])
        (self.train/'best.pth').symlink_to(f"epoch_{best['epoch']}.pth")
        w.dump(self.train/'curve.json',curve)
        w.dump(self.train/'best.json',best)

    def test_rule(self):
        for scores,first in [([.9,.8,.7],9),([.9,.8,.85],None),([.9,.8,.8,.7],None),
                             ([.9,.8,.81,.82],None),([.9,.8,.7,.95],9),([.9,.8,.95,.94,.93],11)]:
            with self.subTest(scores=scores):
                d = w.decisions(rows(scores),self.c['val_epochs'])
                self.assertEqual(d['trigger'],first)
                self.assertEqual(d['best']['pdms'],max(scores))
        self.assertEqual(w.decisions(rows([.9,.8,.7]),[7,8,9])['best']['epoch'],7)
        for bad in [rows([.9,float('nan')]),rows([.9,.8,.7])[::2]]:
            with self.assertRaises(ValueError):
                w.decisions(bad,self.c['val_epochs'])

    def test_natural_complete(self):
        self.checkpoints(rows([.8,.7,.9,.85,.92,.91]))
        (self.base/'run.exit').write_text('0')
        with patch('signal.pidfd_send_signal') as sig:
            w.monitor()
            sig.assert_not_called()
        self.assertEqual(w.load(self.auto/'adopted.json')['reason'],'max_epochs')

    def test_crash_is_not_early_stop(self):
        self.checkpoints(rows([.9,.8,.7]))
        (self.base/'run.exit').write_text('1')
        with self.assertRaises(RuntimeError):
            w.monitor()
        self.assertFalse((self.auto/'adopted.json').exists())

    @patch.object(w,"TORCH",999999999)
    def test_adopt_epoch_nine(self):
        curve = rows([.9,.8,.7])
        self.checkpoints(curve)
        log = self.train/'run.log'
        log.write_text('[V4-L val ep9]')
        def finish():
            log.write_text(f'SignalException: Process {w.TORCH} got signal: 15')
            (self.base/'run.exit').write_text('1')
        with patch.object(w,'identify'), patch('os.pidfd_open',return_value=99), \
             patch('os.close'), patch('signal.pidfd_send_signal') as sig, patch('time.sleep',side_effect=lambda _:finish()):
            w.monitor()
            sig.assert_called_once_with(99,15)
        decision = w.load(self.auto/'adopted.json')
        self.assertEqual(decision['reason'],'two_declines')
        self.assertEqual(decision['best']['epoch'],7)
        self.assertEqual(decision['last']['epoch'],9)

    def test_wrong_process(self):
        with patch('signal.pidfd_send_signal') as sig:
            self.checkpoints(rows([.9,.8,.7]))
            with self.assertRaises((AssertionError,FileNotFoundError)):
                w.monitor()
            sig.assert_not_called()

    def test_unfinished(self):
        self.checkpoints(rows([.9,.8,.7]))
        (self.train/'epoch_9.pth').write_bytes(b'partial')
        with self.assertRaises(zipfile.BadZipFile):
            w.verify(self.c,{})

    def test_duplicate(self):
        with w.lock(self.auto/'main.lock'):
            with self.assertRaises(BlockingIOError):
                w.lock(self.auto/'main.lock')

    @patch('shutil.disk_usage')
    def test_eval_crash_resume(self,usage):
        usage.return_value.free = 1<<40
        out = self.auto/'result.json'
        args = ['v4l','fake',[self.cfg],[out]]
        driver = p.Driver()
        with self.assertRaises(RuntimeError):
            driver.step(*args,[sys.executable,'-c','raise SystemExit(19)'])
        self.assertFalse((self.auto/'v4l_fake.done.json').exists())
        def success():
            w.dump(out,{'passed':True})
            return 0
        p.Driver().step(*args,success)
        p.Driver().step(*args,lambda:self.fail('already done'))
        out.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            p.Driver().step(*args,success)

    def test_interrupted_download(self):
        name = 'preview.onnx'
        def interrupt(path,stream):
            stream.write(b'prefix')
            raise subprocess.TimeoutExpired('ssh',10)
        args = self.auto,name,w.digest(self.cfg),self.cfg
        with self.assertRaises(subprocess.TimeoutExpired):
            pull.transfer(*args,interrupt)
        self.assertFalse((self.auto/name).exists())
        pull.transfer(*args,lambda path,f:f.write(path.read_bytes()))
        self.assertEqual(w.digest(self.auto/name),w.digest(self.cfg))


if __name__=='__main__':
    unittest.main()
