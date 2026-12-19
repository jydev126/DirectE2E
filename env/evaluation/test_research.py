"""CPU-only regression checks; generated inputs stay in an isolated temporary directory."""
import csv
import gzip
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import json

import numpy as np

from . import research_store as store, research_query as q, research as cli, research_export as producer
from .research_import import candidates, align, attach_v1


class Research(unittest.TestCase):
    def test_navhard_separate_synthetic_start_and_log_reference(self):
        from . import research_scene as scene
        log = 'example'
        rows = [dict(log_name=log,timestamp=i*500000,token=str(i)) for i in range(17)]
        lookup = {r['token']:i for i,r in enumerate(rows)}
        poses = np.zeros((17,3))
        poses[8] = [10,10,0]
        f = dict(timestamp=4000000,reference='8',parent='0',anns={})
        ctx = dict(scene_id='s',pose=[11,8,.2])
        with patch.object(scene,'source',return_value=(f,None)), \
             patch.object(scene,'sensor_log',return_value=(rows,lookup,poses)), \
             patch.object(scene,'cameras',return_value=[]),patch.object(scene,'actors',return_value=[]):
            result = scene.render('navhard',log,'s2',ctx)
            self.assertEqual(result['reference_parent'],'0')
            np.testing.assert_allclose(result['reference_delta'],[1,-2,.2])
            self.assertEqual([r['token'] for r in result['window']],['s2']+list(map(str,range(9,17))))
            self.assertEqual(result['window'][-1]['dt'],4000000)
            f['timestamp'] += 500000
            with self.assertRaises(ValueError):
                scene.render('navhard',log,'s2',ctx)

    def test_sensor_window_uses_actual_times_and_drops_gaps(self):
        from .research_scene import timeline
        rows = [dict(log_name='L',timestamp=t,token=str(i)) for i,t in
                enumerate([0,500305,999810,2000000])]
        self.assertEqual(timeline(rows,1),[
            dict(index=-1,dt=-500305,token='0'),dict(index=0,dt=0,token='1'),
            dict(index=1,dt=499505,token='2')])
        rows[2]['log_name']='other'
        self.assertEqual(len(timeline(rows,1)),2)

    def test_nearby_frames_reuse_world_geometry(self):
        from . import research_scene as scene
        with patch.object(scene,'map_layers',return_value={'lane':[]}) as layers:
            scene.tile.cache_clear()
            self.addCleanup(scene.tile.cache_clear)
            for pose in ([1,3,0],[7,11,1.5]):
                tile=scene.view_map(dict(location='L',pose=pose))
                self.assertEqual(tile['origin'],[0,0])
            self.assertEqual(layers.call_count,1)
            scene.view_map(dict(location='L',pose=[100,0,0]))
            self.assertEqual(layers.call_count,2)

    def test_drift_requires_consistent_layers_and_times(self):
        from .research_drift import classify
        pair = [[.6,0,180,100],[.5,.1,175,100]]
        reverse = [[-.6,0,180,100],[-.5,.1,175,100]]
        self.assertEqual(classify([pair,pair]),'drift')
        self.assertEqual(classify([pair,reverse]),'other')
        self.assertEqual(classify([pair,[pair[0],reverse[0]]]),'uncertain')
        self.assertEqual(classify([pair,pair],.7),'other')

    def test_traffic_cache_isolated_by_snapshot_and_context(self):
        from . import research_http as http, research_traffic as traffic
        worker = http.TrafficWorker()
        with patch.object(traffic, 'STORE', self.base), patch.object(http.subprocess, 'Popen') as start:
            for snapshot, token in [('a', 'anchor'), ('a', 'context'), ('b', 'context')]:
                path = traffic.cache_path(snapshot, token)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(gzip.compress(json.dumps([snapshot, token]).encode()))
            for snapshot, token in [('a', 'anchor'), ('a', 'context'), ('b', 'context')]:
                data = worker.get('v4', 'navtest', token, snapshot)
                self.assertEqual(json.loads(gzip.decompress(data)), [snapshot, token])
            with self.assertRaises(ValueError):
                worker.get('v4', 'navtest', '../context', 'a')
            start.assert_not_called()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for module in (q,store):
            p = patch.object(module,'STORE',self.base)
            p.start()
            self.addCleanup(p.stop)
        self.make('a')
        self.make('b',True)

    def make(self,name,reverse=False,protocol='test'):
        meta = dict(run_id=name,model='toy',method='original',checkpoint_sha256='abc',
                    split='navtest',protocol=protocol)
        tokens = ['c','b','a']
        if reverse:
            tokens.reverse()
        pool = dict(candidates=np.zeros((3,2,8,3),np.float16),score=np.ones((3,2),np.float16),
                    z_safe=np.zeros((3,2,3)),z_im=np.ones((3,2)))
        pool['candidates'][:,1,:,:] = .12345
        arrays = candidates(meta,pool,np.ones(3,dtype=int),np.full((3,8,3),.12345,np.float32))
        rows = [dict(token=t,log_name='test',epdms=float(t=='a') if reverse else float(t!='a'),
                     dac=float(t!='a'),selected=1,original_selected=1) for t in tokens]
        ctx = [dict(raw_index=ord(t),time_us=ord(t),location='test',density=1,command=[0,1],
                    ego=[1,2,3,4],expert_valid=False) for t in tokens]
        v = np.ones((3,2,7))
        v[:,1,6] = 0
        attach_v1(rows,None,arrays,v)
        return store.publish(meta,rows,ctx,arrays,store.Evidence(),time.monotonic())

    def test_alignment(self):
        r = q.query('a',compare='b',where='a.epdms=0 AND b.epdms>0',order='trajectory_delta')
        self.assertEqual([x['token'] for x in r['rows']],['a'])
        self.make('c',protocol='different')
        with self.assertRaises(ValueError):
            q.query('a',compare='c')
        with self.assertRaises(ValueError):
            align(dict(tokens=np.array(['a','a'])),['a','b'])

    def test_original(self):
        d = q.frame('a','navtest','a')
        self.assertEqual(d['row']['selected'],1)
        self.assertEqual(d['row']['oracle_gap'],1.)
        self.assertAlmostEqual(d['arrays']['candidates'][1][0][0],.12345)
        self.assertIsNone(d['row']['ec'])
        self.assertEqual(q.query('a',where='exists (select 1 from candidates x where x.frame=a.rowid and x.pdms>.9)')['total'],3)

    def test_sets(self):
        q.query('a',limit=2,seed=2,save='pick')
        self.assertEqual(q.query('a',collection='pick')['total'],2)
        self.assertEqual(q.query('a',dedupe=True)['total'],1)
        q.annotate('a','navtest','c','★','test')
        self.assertEqual(q.query('a',where="tag='★'")['total'],1)
        self.assertEqual(len(q.query('a',group='log_name')['rows']),1)
        for expr in ('1; delete from scenes','load_extension(1)','1 union select 1'):
            with self.assertRaises(ValueError):
                q.query('a',where=expr)

    def test_external(self):
        p = self.base/'rows.jsonl'
        row = dict(run_id='a',protocol='test',split='navtest',token='c',method='e2',candidate_idx=0,gap=1)
        p.write_text(json.dumps(row))
        q.import_fields('a','navtest',p)
        self.assertEqual(q.frame('a','navtest','c')['diagnostics'][0]['fields']['gap'],1)
        p.write_text(json.dumps(dict(row,protocol='wrong')))
        with self.assertRaises(ValueError):
            q.import_fields('a','navtest',p)
        p = p.with_suffix('.csv')
        with p.open('w') as f:
            writer = csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        q.import_fields('a','navtest',p)
        sql = """exists (select 1 from diagnostics d where d.snapshot=:snapshot and d.token=a.token
                    and d.candidate_idx=0 and json_extract(d.fields,'$.gap')=1)"""
        self.assertEqual(q.query('a',where=sql)['total'],1)

    def test_auto(self):
        queue = self.base/'queue'
        source = self.base/'model'
        source.write_text('source')
        data = dict(tokens=np.array(['t']), logs=np.array(['log']), selected=np.array([1]),
                    candidates=np.zeros((1,2,8,3)), prediction=np.zeros((1,8,3)),
                    head_junction=np.ones((1,2)), scene_pdms=np.array([.93]))
        part = producer.write_shard(self.base,0,**data)
        self.assertEqual(producer.write_shard(self.base,0,**data),part)
        with self.assertRaises(AssertionError):
            producer.write_shard(self.base,0,**dict(data,selected=np.array([0])))
        producer.finish([part],run_id='automatic',split='navtest',model='demo',method='custom',
                        protocol='test',metric_cache='v1',code='demo',checkpoint=source,config=source,
                        epoch=1,weight='ema',frames=1,queue=queue)
        ctx = dict(raw_index=0,time_us=1,location='test',density=1,command=[1,0],
                   ego=[0,0,0,0],expert_valid=False)
        with patch.object(cli,'STORE',self.base), patch.object(cli,'QUEUE',queue), \
                patch('env.evaluation.research_import.contexts',return_value=[ctx]) as prepare:
            for _ in range(2):
                cli.scan(auto=True,run='automatic')
            self.assertEqual(prepare.call_count,1)
        self.assertEqual(q.frame('automatic','navtest','t')['arrays']['head_junction'],[1.,1.])
        source.write_text('changed')
        with self.assertRaises(ValueError):
            store.verify(store.manifest(store.path_for('automatic','navtest'))['files'],deep=True)

    def test_resume(self):
        # Interrupt just after a committed batch. The public snapshot remains readable.
        n = 513
        def replace():
            ctx = dict(raw_index=0,time_us=0,location='test',density=1,command=[0,1],
                       ego=[1,2,3,4],expert_valid=False)
            rows = [dict(token=str(i),log_name='test',selected=0,original_selected=0) for i in range(n)]
            return store.publish(dict(run_id='a',split='navtest',protocol='test'),rows,[ctx]*n,
                                 dict(prediction=np.zeros((n,8,3))),store.Evidence(),time.monotonic())
        original = store.derived
        def interrupt(row,ctx,arrays,i):
            if i==512:
                raise RuntimeError()
            original(row,ctx,arrays,i)
        with patch.object(store,'derived',interrupt), self.assertRaises(RuntimeError):
            replace()
        self.assertEqual(q.query('a')['total'],3)
        with patch.object(store,'derived',wraps=original) as compute:
            replace()
            self.assertEqual(compute.call_count,1)
        self.assertEqual(q.query('a')['total'],n)


if __name__=='__main__':
    unittest.main()
