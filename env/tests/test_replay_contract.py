"""Regression checks for model routing, weight identity and corrupt replay rejection."""
import base64
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from env.evaluation.replay_contract import is_e2e_config, validate_e2e_checkpoint
from env.evaluation import val_replay_server as server
from env.runtime import ROOT, atomic_json


class ReplayContractTest(unittest.TestCase):
    def test_training_versions_use_their_own_config_and_weights(self):
        source = ROOT / 'configs/e2e/nuscenes_base.json'
        depth = json.loads(source.read_text())
        no_depth = json.loads(source.read_text())
        no_depth['model']['depth_net']['loss_depth_weight'] = 0
        no_depth.pop('filter_incomplete_train', None)
        with TemporaryDirectory() as tmp:
            directories = [Path(tmp) / name for name in ('depth_run', 'original_run')]
            for folder, cfg in zip(directories, (depth, no_depth)):
                atomic_json(folder / 'resolved_config.json', cfg)
                (folder / 'epoch_12.pth').touch()
                (folder / 'epoch_9.pth').touch()
            app = server.App(SimpleNamespace(out=Path(tmp) / 'out', devices='6,7', e2e_cache=Path(tmp),
                                            model=[(str(source), str(p)) for p in directories]))
            self.assertEqual(list(app.runs[source.name]), ['depth_run', 'original_run'])
            self.assertIn('无深度监督', app.run_info[source.name][1]['label'])
            self.assertEqual(app.catalog[source.name][0], directories[0] / 'resolved_config.json')
            with patch.object(server.subprocess, 'Popen', return_value=Mock(pid=12345)), \
                    patch.object(server.threading, 'Thread'), patch.object(app, 'running', return_value=False):
                for folder, cfg in zip(directories, (depth, no_depth)):
                    for label, key in (('ema', 'ema'), ('raw', 'model')):
                        ident = app.start(dict(dataset='nuScenes', config=source.name, run=folder.name,
                                               weight=f'epoch_12.pth#{label}'))
                        job = server.read(app.root / ident / 'job.json')
                        self.assertEqual(job['checkpoint'], str(folder / 'epoch_12.pth'))
                        self.assertEqual(job['model'], source.name)
                        self.assertEqual(job['source_config'], str(source))
                        self.assertEqual(server.read(Path(job['config'])), cfg)
                        self.assertEqual(job['weight_key'], key)
                        validate_e2e_checkpoint(dict(config=cfg, ema={}, model={}, step=10, ema_updates=10),
                                                server.read(Path(job['config'])), key)
                with self.assertRaises(KeyError):
                    app.start(dict(dataset='nuScenes', config=source.name, run='missing', weight='epoch_12.pth#ema'))
            app.renderer.shutdown()

    def test_both_architectures_and_weight_catalog(self):
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / 'weights'
            weights.mkdir()
            for epoch in (2, 9, 12):
                (weights / f'epoch_{epoch}.pth').touch()
            configs = [ROOT / 'configs/e2e' / name for name in ('nuscenes_base.json', 'nuscenes_gtrs_scorer.json')]
            for cfg in configs:
                self.assertTrue(is_e2e_config(cfg))
            self.assertFalse(is_e2e_config(ROOT / 'configs/bev_next/bev_planner.py'))
            app = server.App(SimpleNamespace(out=Path(tmp) / 'out', devices='6,7', e2e_cache=Path(tmp),
                                           model=[(str(c), str(weights)) for c in configs]))
            for cfg in configs:
                entries = app.catalog[cfg.name][1]
                self.assertEqual(list(entries)[:2], ['epoch_12.pth#ema', 'epoch_12.pth#raw'])
                self.assertEqual(entries['epoch_12.pth#raw'][1], 'model')
            app.renderer.shutdown()

    def test_wrong_architecture_and_checkpoint_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'unknown.json'
            path.write_text('{"arch_version":"e2e_nuscenes_typo","dataset":"nuscenes"}')
            with self.assertRaises(ValueError):
                is_e2e_config(path)
        cfg = json.loads((ROOT / 'configs/e2e/nuscenes_base.json').read_text())
        cp = dict(config=cfg, model={}, ema={}, step=10, ema_updates=10)
        self.assertEqual(validate_e2e_checkpoint(cp, cfg, 'raw'), 'model')
        self.assertEqual(validate_e2e_checkpoint(cp, cfg, 'ema'), 'ema')
        with self.assertRaises(ValueError):
            validate_e2e_checkpoint(cp, {**cfg, 'arch_version': 'e2e_nuscenes_direct_gtrs_scorer'}, 'ema')
        with self.assertRaises(ValueError):
            validate_e2e_checkpoint({**cp, 'ema_updates': 9}, cfg, 'ema')
        with self.assertRaises(ValueError):
            validate_e2e_checkpoint(cp, cfg, 'typo')

    def test_device_selection_fails_closed(self):
        for devices in ([], ['0'], ['4', '4'], ['7', '8']):
            with self.assertRaises(ValueError):
                server._validate_devices(devices)
        with TemporaryDirectory() as tmp, patch.dict('os.environ', DIRECTE2E_PPU_RUNTIME=tmp):
            with self.assertRaises(FileNotFoundError):
                server._guarded_env('6')

    def test_partial_coverage_and_same_size_corruption_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'work_dirs/fb_mmp/val_geometry/manifest.json', {'tokens': ['token']})
            job = root / 'job'
            identity = {'config': 'nuscenes_gtrs_scorer.json', 'checkpoint_sha256': 'sha'}
            proposals = np.zeros((64, 6, 2)).tolist()
            row = dict(index=0, token='token', scene='scene-0003', proposals=proposals,
                       conditions={'normal': proposals[0]}, selected_index=0, quality_probs=[.5] * 6)
            atomic_json(job / 'predictions/scene-0003.json', [row])
            heat = dict(scene='scene-0003', shape=[2, 128, 128], checkpoint='sha', model=identity['config'],
                        frames=[dict(index=0, token='token', raw='')])
            dest = job / 'attribution/scene-0003.json.gz'
            dest.parent.mkdir()
            def save(value):
                grid = np.full((2, 128, 128), value, dtype='<f4')
                heat['frames'][0]['raw'] = base64.b64encode(grid.tobytes()).decode()
                with gzip.open(dest, 'wt') as f:
                    json.dump(heat, f)
            with patch.object(server, 'ROOT', root):
                save(0.)
                self.assertEqual(server.verify_predictions(job, identity, complete=False), 1)
                with self.assertRaises(ValueError):
                    server.verify_predictions(job, identity)
                for corrupt in (float('nan'), float('inf'), -1.):
                    save(corrupt)
                    with self.assertRaises(ValueError):
                        server.verify_predictions(job, identity, complete=False)
                save(0.)
                heat['weight_key'] = 'ema'
                save(0.)
                with self.assertRaises(ValueError):
                    server.verify_predictions(job, {**identity, 'weight_key': 'model'}, complete=False)
                del heat['weight_key']
                heat['frames'][0]['selectedIndex'] = 1
                save(0.)
                with self.assertRaises(ValueError):
                    server.verify_predictions(job, identity, complete=False)
                del heat['frames'][0]['selectedIndex']
                save(0.)
                row['selected_index'] = 64
                atomic_json(job / 'predictions/scene-0003.json', [row])
                with self.assertRaises(ValueError):
                    server.verify_predictions(job, identity, complete=False)


if __name__ == '__main__':
    unittest.main()
