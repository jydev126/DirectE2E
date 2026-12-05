"""Regression tests for experiment identity and completeness (no training)."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
from runtime import ROOT, atomic_json, bind_identity, configure_training_batch, load_config
from val_curve import artifact_hashes, summarize


class TrainingBatchTests(unittest.TestCase):
    def config(self, *overrides):
        return load_config(ROOT / 'configs/bev_next/bev_planner_ego_query.py', overrides)

    def test_device_counts_preserve_protocol(self):
        for devices in (1, 2, 4, 8):
            cfg = self.config()
            configure_training_batch(cfg, devices)
            self.assertEqual(cfg.data.samples_per_gpu * devices, 32)
            self.assertEqual(cfg.runner.max_iters, 10548)
            self.assertEqual(cfg.optimizer.lr, 1e-4)
            self.assertEqual(cfg.checkpoint_config.interval, 879)
            self.assertTrue(cfg.data.train.serialized_infos)

    def test_global_batch_override_preserves_epochs(self):
        cfg = self.config('global_batch_size=8', 'data.workers_per_gpu=2')
        configure_training_batch(cfg, 2)
        self.assertEqual(cfg.data.samples_per_gpu, 4)
        self.assertEqual(cfg.data.workers_per_gpu, 2)
        self.assertEqual(cfg.num_iters_per_epoch, 3516)
        self.assertEqual(cfg.runner.max_iters, 42192)
        self.assertEqual(cfg.checkpoint_config.interval, 3516)
        self.assertEqual(cfg.evaluation.interval, 42192)
        self.assertEqual(cfg.custom_hooks[0].interval, 7032)
        self.assertEqual(cfg.optimizer.lr, 1e-4)

    def test_resolved_snapshot_can_be_loaded_again(self):
        cfg = self.config('global_batch_size=8')
        configure_training_batch(cfg, 2)
        before = copy.deepcopy(cfg._cfg_dict)
        configure_training_batch(cfg, 2)
        self.assertEqual(cfg._cfg_dict, before)

    def test_invalid_allocation_rejected(self):
        for devices in (0, 3, 64):
            with self.assertRaises(ValueError):
                configure_training_batch(self.config(), devices)
        with self.assertRaises(ValueError):
            configure_training_batch(self.config('data.samples_per_gpu=4'), 4)

    def test_custom_iteration_schedule_not_silently_rescaled(self):
        with self.assertRaises(ValueError):
            configure_training_batch(self.config('global_batch_size=8', 'runner.max_iters=100'), 2)

    def test_upstream_config_without_global_batch_unchanged(self):
        cfg = load_config(ROOT / 'configs/bev_next/bev_planner_plus.py')
        before = copy.deepcopy(cfg._cfg_dict)
        configure_training_batch(cfg, 8)
        self.assertEqual(cfg._cfg_dict, before)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def sample(self, index=0, token='a', scene='scene0'):
        return dict(index=index, token=token, scene_token=scene, valid_mask=[1]*6,
                    pred=[[0., 0.]]*6, gt=[[0., 0.]]*6, pred_global=[[0., 0.]]*7,
                    val_loss_plan_reg=.2,
                    metrics={'fut_valid_flag': True,
                             **{f'{name}_{h}s': .1 for name in ('plan_L2', 'plan_obj_box_col', 'plan_obj_box_col_plus') for h in (1,2,3)}})

    def rank(self, row, rank=0, world=1, total=1, scenes=1, limit=0):
        atomic_json(self.folder / f'rank{rank}.meta.json',
                    dict(dataset_frames=total, dataset_scenes=scenes, rank=rank, world_size=world, limit=limit,
                         expected=[{key: row[key] for key in ('index', 'token', 'scene_token', 'valid_mask')}]))
        (self.folder / f'rank{rank}.jsonl').write_text(json.dumps(row)+'\n')

    def test_changed_checkpoint_preserves_old_provenance(self):
        bind_identity(self.folder, {'checkpoint_sha256':'first', 'config':'a'})
        before=(self.folder/'provenance.json').read_bytes()
        with self.assertRaises(ValueError):
            bind_identity(self.folder, {'checkpoint_sha256':'second', 'config':'a'})
        self.assertEqual(before,(self.folder/'provenance.json').read_bytes())

    def test_changed_config_and_code_rejected(self):
        identity={'checkpoint':'same','config':'first','code':{'model.py':'one'}}
        bind_identity(self.folder,identity)
        for field,value in [('config','second'),('code',{'model.py':'two'})]:
            changed=dict(identity);changed[field]=value
            with self.assertRaises(ValueError): bind_identity(self.folder,changed)

    def test_same_content_reusable(self):
        identity={'checkpoint':'same','config':'same'}
        bind_identity(self.folder,identity)
        bind_identity(self.folder,dict(reversed(list(identity.items()))))

    def test_legacy_unversioned_output_rejected(self):
        self.rank(self.sample())
        with self.assertRaises(ValueError): bind_identity(self.folder,{'config':'new'})

    def test_legacy_head_provenance_rejected_without_rewrite(self):
        atomic_json(self.folder/'provenance.json',{'head':'historical'})
        before=(self.folder/'provenance.json').read_bytes()
        with self.assertRaises(ValueError): bind_identity(self.folder,{'config':'new'})
        self.assertEqual(before,(self.folder/'provenance.json').read_bytes())

    def test_full_summary_uses_actual_counts(self):
        self.rank(self.sample())
        result=summarize(self.folder,1,'raw')
        self.assertTrue(result['full_dataset'])
        self.assertEqual((result['frames'],result['valid_frames']),(1,1))
        self.assertAlmostEqual(result['CR_avg'],10.)

    def test_subset_not_claimed_as_full(self):
        self.rank(self.sample(),total=20,scenes=2,limit=1)
        self.assertFalse(summarize(self.folder,1,'probe')['full_dataset'])

    def test_missing_frames_rejected(self):
        self.rank(self.sample(),total=2)
        with self.assertRaises(AssertionError): summarize(self.folder,1,'raw')

    def test_duplicate_tokens_across_ranks_rejected(self):
        self.rank(self.sample(),rank=0,world=2,total=2,scenes=2)
        self.rank(self.sample(1,'a','scene1'),rank=1,world=2,total=2,scenes=2)
        with self.assertRaises(AssertionError): summarize(self.folder,2,'raw')

    def test_scene_cannot_cross_ranks(self):
        self.rank(self.sample(),rank=0,world=2,total=2,scenes=1)
        self.rank(self.sample(1,'b','scene0'),rank=1,world=2,total=2,scenes=1)
        with self.assertRaises(AssertionError): summarize(self.folder,2,'raw')

    def test_corrupt_prediction_rejected(self):
        row=self.sample();self.rank(row)
        before=artifact_hashes(self.folder,1)
        row['pred'][0][0]=float('nan')
        (self.folder/'rank0.jsonl').write_text(json.dumps(row)+'\n')
        self.assertNotEqual(before,artifact_hashes(self.folder,1))
        with self.assertRaises(AssertionError): summarize(self.folder,1,'raw')


class EMAResumeTests(unittest.TestCase):
    def test_counter_follows_selected_checkpoint_iteration(self):
        import torch
        from types import SimpleNamespace
        from mmdet3d.core.hook.ema import MEGVIIEMAHook
        for iteration in (0, 123, 6153):
            model=torch.nn.Module();model.module=torch.nn.Linear(2,2)
            runner=SimpleNamespace(model=model,iter=iteration)
            hook=MEGVIIEMAHook(init_updates=10560,resume_updates=True)
            hook.before_run(runner)
            self.assertEqual(runner.ema_model.updates,10560+iteration)
            for key,value in model.module.state_dict().items():
                torch.testing.assert_close(runner.ema_model.ema.state_dict()[key],value)


if __name__=='__main__':
    unittest.main()
