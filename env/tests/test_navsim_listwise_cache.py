"""Fail-closed cache tests: corruption, partial writes, split and column identity."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from env.e2e.listwise_cache import (METRICS, atomic_json, binding, identity, immutable_json,
                                   load_shard, manifest, save_shard, validate_arrays)


class CacheTest(unittest.TestCase):
    def arrays(self):
        return dict(tokens=np.array(['a']), poses64=np.zeros((1,64,8,3),np.float32),
            target=np.zeros((1,8,3),np.float32), ade=np.zeros((1,64),np.float32),
            selected=np.zeros(1,np.int64), native_score=np.zeros((1,64),np.float32),
            ego_status=np.zeros((1,4),np.float32), command=np.zeros((1,4),np.float32))

    def test_atomic_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'shard.npz';b={'identity':'fixed'};x=self.arrays()
            p.with_name(p.name+'.part').write_bytes(b'partial')
            self.assertIsNone(load_shard(p,b,['a']))
            save_shard(p,x,b)
            self.assertIsNotNone(load_shard(p,b,['a']))
            self.assertFalse(p.with_name(p.name+'.part').exists())
            with self.assertRaises(ValueError):load_shard(p,{'identity':'changed'},['a'])
            with self.assertRaises(ValueError):load_shard(p,b,['wrong'])
            blob=bytearray(p.read_bytes());blob[-1]^=1;p.write_bytes(blob)
            with self.assertRaises(ValueError):load_shard(p,b,['a'])

    def test_metrics_order_ade_and_finite(self):
        x=self.arrays();x.update(metrics=np.zeros((1,64,7)),metric_names=np.array(METRICS))
        validate_arrays(x,['a'],True)
        x['metric_names'][2:4]=x['metric_names'][[3,2]]
        with self.assertRaises(ValueError):validate_arrays(x,['a'],True)
        x=self.arrays();x['ade'][0,0]=1
        with self.assertRaises(ValueError):validate_arrays(x,['a'])
        x=self.arrays();x['poses64'][0,0,0,0]=np.nan
        with self.assertRaises(ValueError):validate_arrays(x,['a'])

    def test_immutable_identity_and_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.json';ident={'files':{}}
            d=dict(schema=1,identity=ident,identity_sha256=identity(ident),split='train',
                   records=[dict(token='a',split='train')])
            immutable_json(p,d);immutable_json(p,d);manifest(p,verify_sources=False)
            with self.assertRaises(ValueError):immutable_json(p,{**d,'split':'val'})
            for bad in ({**d,'split':'navtest'}, {**d,'records':[dict(token='a',split='val')]},
                        {**d,'records':d['records']*2}):
                atomic_json(p,bad)
                with self.assertRaises(ValueError):manifest(p,verify_sources=False)


if __name__=='__main__':unittest.main()
