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
from env.evaluation import navsim_contract as navsim
from env.evaluation.navsim_scene_replay import actors, cameras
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
            guard = Path(tmp) / 'navsim_device_guard.so'
            guard.touch()
            for device, visible in ((None, ''), ('6', '6')):
                env = server._guarded_env(device)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], visible)
                self.assertIn(str(guard), env['LD_PRELOAD'].split(':'))
                self.assertEqual(env['DIRECTE2E_PHYSICAL_PPU_GUARD'], '4,5,6,7')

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


class NavsimReplayTest(unittest.TestCase):
    def test_versions_scope_and_dataset_isolation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = []
            for name in navsim.LABELS:
                cfg = ROOT / ('configs/navsim' if name.startswith('bev_') else 'configs/e2e') / name
                directory = root / cfg.stem
                epochs = server.read(cfg)['epochs']
                done = dict(epochs=epochs, step=epochs*2660, ema_updates=epochs*2660)
                if name == navsim.LISTWISE:
                    done = dict(stage='train', updates=21272)
                atomic_json(directory / 'completed.json', done)
                for ep in (1, epochs):
                    (directory / f'epoch_{ep}.pth').touch()
                if name == navsim.LISTWISE:
                    (directory / 'best_ema.pth').touch()
                models.append((cfg, directory))
            nu = ROOT / 'configs/e2e/nuscenes_base.json'
            models.append((nu, root / 'navsim_base'))
            args = SimpleNamespace(out=root / 'out', devices='6,7', e2e_cache=root, model=models)
            logs = {'scene-0001': [{'log': 'log', 'index': 0, 'token': 'token'}]}
            with patch.object(server, 'digest', return_value='sha'), patch.object(navsim, 'load_validation',
                    return_value=({'identity': {'data_root': '/data'}}, logs)):
                app = server.App(args)
            self.addCleanup(app.renderer.shutdown)
            self.assertEqual(app.datasets[nu.name], 'nuScenes')
            with patch.object(server.subprocess, 'Popen', return_value=Mock(pid=12345)), \
                    patch.object(server.threading, 'Thread'), patch.object(app, 'running', return_value=False):
                for name in navsim.LABELS:
                    self.assertEqual(app.datasets[name], 'NAVSIM')
                    for label in ('raw', 'ema'):
                        body = dict(config=name, dataset='NAVSIM', scope='scene-0001', weight='epoch_1.pth#'+label)
                        job = server.read(app.root / app.start(body) / 'job.json')
                        self.assertEqual(job['weight_key'], label if name == navsim.LISTWISE or label=='ema' else 'model')
                        self.assertEqual((job['total_scenes'], job['total_frames']), (1, 1))
                    with self.assertRaises(ValueError):
                        app.start(dict(body, dataset='nuScenes'))
                    with self.assertRaises(ValueError):
                        app.start(dict(body, scope='scene-0999'))
                with self.assertRaises(ValueError):
                    app.start(dict(body, config=nu.name))
                with self.assertRaises(KeyError):
                    app.start(dict(body, weight='../other.pth#ema'))
                item = server.read(app.root / app.start(dict(body, config=navsim.LISTWISE, scope=None,
                                                            weight='best_ema.pth#ema')) / 'job.json')
                self.assertEqual(item['total_frames'], 18179)
                self.assertEqual(item['weight_key'], 'ema')

    def test_checkpoint_and_incomplete_training(self):
        cfg_path = ROOT / 'configs/e2e' / navsim.LISTWISE
        cfg = navsim.validate_config(cfg_path)
        cp = dict(config=cfg, epoch=1, ema_updates=2659, update=2659, raw={}, ema={})
        navsim.validate_checkpoint(cp, cfg, Path('epoch_1.pth'), 'raw', listwise=True)
        for invalid in [dict(cp, config={}), dict(cp, ema_updates=2658), dict(cp, epoch=2)]:
            with self.assertRaises(ValueError):
                navsim.validate_checkpoint(invalid, cfg, Path('epoch_1.pth'), 'ema', listwise=True)
        with TemporaryDirectory() as tmp:
            atomic_json(Path(tmp) / 'completed.json', dict(stage='train', updates=3963))
            (Path(tmp) / 'epoch_8.pth').touch()
            with self.assertRaises(ValueError):
                navsim.registration(cfg_path, Path(tmp))

    def test_log_and_quality_contract(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            model = 'navsim_v4_kinematic.json'
            info = dict(config=model, model=model, checkpoint_sha256='hash', weight_key='ema',
                        dataset='NAVSIM', manifest='file', manifest_sha256='sha',
                        quality_names=navsim.quality_names(model), scope='scene-0001')
            rec = dict(index=0, log='log', token='tok')
            proposals = np.zeros((64, 8, 2)).tolist()
            row = dict(**rec, scene=info['scope'], proposals=proposals, proposal_yaws=np.zeros((64,8)).tolist(),
                       gt=proposals[0], gt_yaws=[0.]*8, conditions={'normal': proposals[0]},
                       selected_index=2, quality_probs=[.1, .2, .3])
            heat = dict(index=0, token='tok', selectedIndex=2, gridToEgo=[1, 0, 0, 1, 0, 0],
                        raw=base64.b64encode(bytes(2*128*128*4)).decode())
            (job/'attribution').mkdir()
            with gzip.open(job/'attribution/scene-0001.json.gz', 'wt') as f:
                json.dump(dict(scene=info['scope'], dataset='NAVSIM', shape=[2,128,128],
                               extent=[-16,48,-32,32], frames=[heat], model=model, weight_key='ema',
                               checkpoint='hash'), f)
            with patch.object(navsim, 'load_validation', return_value=(
                    {'records': [rec]}, {'scene-0001': [rec], 'scene-0002': [rec]})):
                path = job/'predictions/scene-0001.json'
                atomic_json(path, [row])
                self.assertEqual(server.verify_predictions(job, info), 1)
                with self.assertRaises(ValueError):
                    server.verify_predictions(job, dict(info, scope=None))
                for bad in [dict(row, log='wrong'), dict(row, selected_index=3),
                            dict(row, quality_probs=[.1]*6), dict(row, gt=proposals[0][:6]),
                            dict(row, proposals=[]), dict(row, token='wrong')]:
                    atomic_json(path, [bad])
                    with self.assertRaises(ValueError):
                        server.verify_predictions(job, info)

    def test_camera_and_actor_conventions(self):
        cams = {c: {'data_path': f'log/{c}/abc.jpg'} for c in navsim.CAMERAS}
        self.assertEqual(len(cameras({'cams': cams}, 'log')), 8)
        cams['CAM_L1']['data_path'] = '../CAM_F0/abc.jpg'
        with self.assertRaises(ValueError):
            cameras({'cams': cams}, 'log')
        obj = actors(dict(gt_boxes=[[2., 1., 0., 5., 2., 1., 0.]], gt_names=['vehicle'],
                          gt_velocity_3d=[[1., 2., 0.]], instance_tokens=['ann'], track_tokens=['track']))[0]
        self.assertEqual(obj['size'], [2., 5.])
        self.assertEqual(obj['vel'], [1., 2.])
        self.assertNotEqual(navsim.quality_names('bev_planner_v2a.json'), navsim.quality_names(navsim.LISTWISE))


if __name__ == '__main__':
    unittest.main()
