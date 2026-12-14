"""Reconstruct frozen top-1 predictions from completed experiment exports, without a visual forward."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import digest, immutable_json, read

METHODS = ('base', 'depth', 'listwise', 'v3', 'v3_adapted', 'v2a')
eq = np.testing.assert_array_equal


def expected_v2a(d):
    # Same float64 zero-fit selection as the cross-model planning report.
    nc, dac, ttc, ep, com = np.moveaxis(1 / (1 + np.exp(-d['z_safe'].astype(float))), -1, 0)
    im = d['z_im'].astype(float)
    im -= np.logaddexp.reduce(im, axis=1, keepdims=True)
    score = (np.log(nc+1e-6) + np.log(dac+1e-6) + np.log((5*ep+5*ttc+2*com)/12+1e-6)
             + .01*im + .2*np.minimum(im+4, 0))
    assert np.isfinite(score).all()
    return score.argmax(1)


def prepare(inputs, out):
    spec = read(inputs)
    models = {k: spec[k] for k in METHODS if k != 'v3_adapted'}
    folders = {k: Path(m['export']) for k, m in models.items()}
    files = {Path(__file__), Path(inputs), Path(spec['metadata'])}
    for k, m in models.items():
        files.update(Path(m[key]) for key in ['config', 'checkpoint', 'table'] if key in m)
        files.add(Path(m['checkpoint']).parent / 'completed.json')
    for k in ('base', 'depth', 'v2a'):
        files.add(folders[k] / 'verified.json')
        if k != 'v2a':
            files.update(folders[k] / f for f in ['trajectories_by_token.jsonl','navtest_merged.csv'])
    rank, v3 = folders['listwise'], folders['v3']
    files.update(rank / f for f in ['choices.npz','delivery.json','delivery_audit.json','official/navtest.csv'])
    files.update(v3 / f for f in ['v3_all64.npz','verified.json','frozen.json','default.csv','adapted.csv'])
    with ThreadPoolExecutor(6) as pool:
        hashes = dict(zip(map(str, sorted(files)), pool.map(digest, sorted(files))))
    print('Inputs hashed',len(hashes),flush=True)
    for k, m in models.items():
        assert hashes[m['checkpoint']] == m['sha256'], k
        done = read(Path(m['checkpoint']).parent / 'completed.json')
        if k in ('base', 'depth', 'v2a'):
            rec = read(folders[k]/'verified.json')
            assert rec['sha256'] == m['sha256'] and rec['weights'] == 'ema' and rec['valid_samples'] == 12146
            assert done['epochs'] == 8 and done['step'] == done['ema_updates'] == 21280
        elif k == 'listwise':
            assert done['updates'] == 21272
        else:
            assert done['epoch'] == 12 and done['updates'] == done['ema_updates'] == 31920
    report = read(rank/'delivery.json')
    for filename, sha in report['reference_sha256'].items():
        assert hashes[filename] == sha
    audit = read(rank/'delivery_audit.json')
    assert audit['passed'] and audit['best']['epoch'] == 5
    assert hashes[str(rank/'choices.npz')] == audit['evidence_sha256'][str(rank/'choices.npz')]
    assert report['frozen']['checkpoint_sha256'] == spec['listwise']['sha256']
    assert report['frozen']['config_sha256'] == hashes[spec['listwise']['config']]
    lock = read(v3/'frozen.json')
    assert lock['epoch'] == 8 and lock['key'] == 'ema' and lock['sha256'] == spec['v3']['sha256']
    assert lock['config_sha256'] == hashes[spec['v3']['config']]
    assert hashes[str(v3/'v3_all64.npz')] == read(v3/'verified.json')['all64_sha256']
    assert hashes[str(v3/'frozen.json')] == read(v3/'verified.json')['lock_sha256']
    with np.load(spec['metadata']) as d:
        tokens, logs, target = d['tokens'], d['log_names'], d['target'][...,:2].astype(float)
    assert len(tokens) == len(set(tokens)) == 12146 and len(set(logs)) == 136
    rows = np.arange(len(tokens))
    predictions, choices, old_scores, checks = {}, {}, {}, {}

    def add(key, table, idx, score_file=None, jsonl=None):
        eq(table['tokens'], tokens)
        assert idx.shape == rows.shape and idx.min() >= 0 and idx.max() < 64
        choices[key] = idx
        poses = table['poses64'][rows, idx]
        old = table['metrics'][rows, idx, 6].astype(float)
        if jsonl:
            data = [json.loads(l) for l in jsonl.read_text().splitlines()]
            by_token = {r['token']:r['poses'] for r in data}
            assert len(by_token) == len(data) == len(tokens)
            exact = np.array([by_token[t] for t in tokens], dtype=np.float32)
            eq(exact[...,:2], poses[...,:2])
            err = float(np.abs(exact[...,2] - poses[...,2]).max())
            assert err < 1e-6
            checks[key+'_max_yaw_error'] = err
            poses = exact
        if score_file:
            with score_file.open() as f:
                data = [r for r in csv.DictReader(f) if r['token'] not in ('average','average_all_frames')]
            by_token = {r['token']: r for r in data}
            assert len(by_token) == len(data) == len(tokens)
            assert all(r.get('valid','True') == 'True' for r in data)
            exact = np.array([float(by_token[t]['score']) for t in tokens])
            if 'index' in data[0]:
                eq(idx, [int(by_token[t]['index']) for t in tokens])
            err = float(np.abs(exact-old).max())
            assert err < 1e-6
            checks[key+'_max_pdms_error'] = err
            old = exact
        assert poses.shape == (len(tokens),8,3) and np.isfinite(poses).all() and np.isfinite(old).all()
        predictions[key], old_scores[key] = poses, old

    with np.load(rank/'choices.npz') as c:
        eq(c['tokens'],tokens)
        eq(c['log_names'],logs)
        eq(c['selected'], c['score'].argmax(1))
        listwise_idx = c['selected']
    for k in ('base', 'depth'):
        with np.load(spec[k]['table']) as table:
            add(k, table, table['selected'], folders[k]/'navtest_merged.csv', folders[k]/'trajectories_by_token.jsonl')
            if k == 'depth':
                add('listwise', table, listwise_idx, rank/'official/navtest.csv')
    with np.load(v3/'v3_all64.npz') as table:
        eq(table['log_names'],logs)
        for key, field, mode in [('v3','selected','default'), ('v3_adapted','adapted','adapted')]:
            params = lock[mode]
            score = table['fixed'] + params['w_im']*table['log_im'] + params['w_prog']*table['progress']
            eq(score.argmax(1),table[field])
            add(key,table,table[field],v3/(mode+'.csv'))
    with np.load(spec['v2a']['table']) as table:
        pos = {t:i for i,t in enumerate(table['tokens'])}
        assert len(pos) == len(table['tokens']) == len(tokens)
        ix = [pos[t] for t in tokens]
        eq(table['logs'][ix],logs)
        take = expected_v2a(table)
        predictions['v2a'] = table['poses64'][ix,take[ix]]
        choices['v2a'] = take[ix]
        old_scores['v2a'] = table['metrics'][ix,take[ix],6].astype(float)
    pred = np.stack([predictions[k] for k in METHODS], axis=1)
    assert np.isfinite(pred).all() and pred.shape == (12146,len(METHODS),8,3)
    ade = np.linalg.norm(pred[...,:2]-target[:,None],axis=-1).mean(-1)
    old = np.column_stack([old_scores[k] for k in METHODS])
    print('Methods',METHODS,'v1 PDMS', old.mean(0),'ADE',ade.mean(0),flush=True)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / 'predictions.npz'
    tmp = out / 'predictions.part.npz'
    np.savez(tmp, tokens=tokens, logs=logs, methods=METHODS, poses=pred, ade=ade, pdms=old,
             selected=np.column_stack([choices[k] for k in METHODS]))
    record = dict(input=spec,sha256=hashes, checks=checks, methods=list(METHODS), v1=old.mean(0).tolist(),
                  samples=len(tokens),logs=len(set(logs)),predictions_sha256=digest(tmp))
    immutable_json(out/'frozen.json', record)
    tmp.replace(dst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    prepare(a.inputs, a.out)
