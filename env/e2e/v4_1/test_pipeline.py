"""CPU checks of the actual stop, resume, dispatch and evaluation paths."""
import tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from . import validation as val,post,queue,recipes
from .io import read,save,sha,ROOT
from .heads import navsim_v4_planner_head as head

class Pipeline(unittest.TestCase):
    def test_recipes(self):
        for k in recipes.MODELS:
            c=recipes.config(k)
            self.assertEqual(c['cache'],str(ROOT))
            self.assertEqual(c['road_cache'],str(ROOT/'geometry'))
            self.assertEqual(c['val_epochs'],list(range(5,c['epochs']+1)))
            self.assertEqual(4*c['per_device_batch_size']*c['accumulation'],32)
        self.assertEqual(8,len(set(recipes.ROOTS.values())))

    def test_legacy_geometry(self):
        from . import losses
        sdf=torch.ones(1,*losses.SHAPE)
        lab=dict(sdf=sdf,has_valid_map=torch.tensor([True]))
        p=torch.zeros(1,1,20,3)
        p[...,0]=181.
        self.assertTrue(head.road_distance(p,lab)[1].all())
        with self.assertRaises(ValueError):
            head.road_distance(p,dict(lab,sdf=torch.zeros(1,288,384)))

    def test_epoch_stop_and_resume(self):
        scores=iter([.91,.9,.9,.93,.92,.91])
        def valid(k,c,e,path,device):
            path.mkdir(parents=True)
            save(path/'metrics.json',dict(val_score=next(scores),slices=dict(all=dict(n=18179))))
        with tempfile.TemporaryDirectory() as folder, patch.object(val,'validate',valid), \
                patch.object(val.dist,'get_rank',return_value=0), patch.object(val.dist,'barrier'),patch.object(val.dist,'broadcast'):
            out=Path(folder)
            net=torch.nn.Linear(1,1)
            opt=torch.optim.AdamW(net.parameters())
            cfg=dict(eval_dir=str(out/'metrics'),epochs=12)
            curve=[]
            for i in range(1,11):
                stop=val.finish_epoch('c',cfg,out,i,net,net,opt,curve,{},'cpu')
                self.assertEqual(stop,i==10)
                start,seen=val.resume(out,net,net,opt,cfg,{})
                self.assertEqual(start,13 if stop else i+1)
                self.assertEqual(seen,curve)
            self.assertEqual(read(out/'best.json')['epoch'],8)
            self.assertEqual(sha(out/'best.ckpt'),sha(out/'epoch_8.ckpt'))
            self.assertTrue((out/'val/epoch_8/metrics.json').exists())

    def test_merge(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            tokens=np.array([str(i) for i in range(13)])
            for rank in range(4):
                ids=np.arange(rank,len(tokens),4)
                p=root/f'rank_{rank}.npz'
                np.savez(p,index=ids,tokens=tokens[ids],poses=np.zeros((len(ids),8,3)),selected=np.zeros(len(ids),int),
                         score=np.zeros((len(ids),64)),checkpoint_sha256='ck')
                save(p.with_suffix('.json'),dict(sha256=sha(p)))
            self.assertEqual(post.merge(root,tokens,'ck')[1].shape,(13,8,3))
            with self.assertRaises(AssertionError): post.merge(root,tokens[::-1],'ck')

    def test_failed_requires_explicit_resume(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(queue,'PLAN',Path(folder)),patch.object(queue,'job') as job:
            save(Path(folder)/'v.json',dict(state='failed',group='0'))
            queue.main('0','v')
            queue.main('1','v',retry=True)
            job.assert_not_called()
            queue.main('0','v',retry=True)
            job.assert_called_once_with('0','v')

    def test_queue(self):
        jobs=[]
        with tempfile.TemporaryDirectory() as folder,patch.object(queue,'PLAN',Path(folder)),patch.object(queue,'job',side_effect=lambda g,k:jobs.append(k)):
            queue.main('0')
            queue.main('1')
            self.assertCountEqual(jobs,recipes.MODELS.keys())
