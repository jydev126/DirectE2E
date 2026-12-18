"""Direct registration against the deployed SQLite replay API. CPU-only on ppu."""
from pathlib import Path
import sys
import time
import json
import numpy as np
from env.evaluation import research_import as imp
from env.evaluation.research_query import import_fields
from env.evaluation.research_store import path_for, manifest, verify
from .watch import load,dump,digest,AUTO


def main(cfg,run,split):
    c = load(cfg)
    root = Path(c['eval_dir'])/('navtest' if split=='navtest' else 'navhard/full')
    imp.MODELS[run] = Path(c['work_dir']).name.removeprefix('navsim_')
    best = load(Path(c['work_dir'])/'train/best.json')
    imp.EPOCH[run] = best['epoch']
    ev = imp.Evidence()
    start = time.monotonic()
    reader = imp.navtest if split=='navtest' else imp.navhard
    meta,rows,context,arrays = reader(ev,run,run,root)
    assert meta['checkpoint_sha256']==best['checkpoint_sha256'] and meta['config_sha256']==digest(cfg)
    assert meta['epoch']==best['epoch'] and meta['precision']==meta['score_precision']=='float32'
    np.testing.assert_array_equal(arrays['score'].argmax(1),[r['selected'] for r in rows])
    arrays['traj_20'] = arrays['traj_40'][:,:,1::2]
    if (root/'geometry.json').is_file():
        source = ev.json(root/'geometry.json')
        g = imp.align(ev.arrays(root/'geometry.npz',source['sha256']),[r['token'] for r in rows])
        arrays.update({k:a for k,a in g.items() if k!='tokens'})
    meta['visual_shards'] = [ev.json(root/f'rank_{i}.json') for i in range(8)]
    assert all(s['binding']['checkpoint']==best['checkpoint_sha256'] for s in meta['visual_shards'])
    published = imp.publish(meta,rows,context,arrays,ev,start)
    path = path_for(run,split)
    assert published['id']==manifest(path)['id']
    verify(published['files'])
    attrs = (root if split=='navtest' else root.parent/'smoke')/'attribution'
    items = [dict(load(p),run_id=run,split=split,protocol=meta['protocol'],snapshot=published['id'])
             for p in sorted(attrs.glob('*.json'))]
    assert len(items)==8
    att = AUTO/f'{run}_{split}_attribution.jsonl'
    att.write_text(''.join(json.dumps(item,allow_nan=False)+'\n' for item in items))
    assert import_fields(run,split,att)==8
    dump(AUTO/f'{run}_{split}_registered.json',dict(id=published['id'],frames=len(rows),index=str(path),
                                                    stats=published['stats'],attributions=len(items)))


if __name__=='__main__':
    main(*sys.argv[1:])
