"""Pair the V4 navtest results with the previously verified NAVSIM v2 comparison."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from env.e2e.listwise_cache import digest, identity, read, atomic_json, immutable_json
from env.e2e.summarize_navsim_epdms import check_rows, NAMES


def load_rows(path, tokens):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    index = {row['token']: row for row in rows}
    assert len(rows) == len(index) == len(tokens)
    return [index[t] for t in tokens]


def freeze_epoch(args):
    """Freeze one requested epoch without changing the original export's source hash."""
    from env.e2e.v4_navtest import chosen, merge
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out, ep = args.out, args.freeze_epoch
    root = out.parent / f'epoch_{ep}'
    lock, pdms = read(root/'lock.json'), read(root/'pdms.json')
    cfg = read(lock['config'])
    assert args.val == Path(cfg['eval_dir'])/'official_summary.json'
    best, last = chosen(cfg, 'best'), chosen(cfg, 'last')
    assert ep in (best, last) and ep == lock['epoch'] == pdms['epoch']
    assert digest(root/'lock.json') == pdms['lock'] and digest(root/'pdms.npz') == pdms['sha256']
    entry, = [x for x in read(args.val)['official'] if x['epoch'] == ep]
    assert entry['checkpoint_sha256'] == lock['sha256']
    source = argparse.Namespace(config=Path(lock['config']), out=out.parent,
                                meta=Path(read(args.baseline/'inputs.json')['metadata']))
    tokens, logs, sel, poses, ade = merge(source, cfg, ep)
    with np.load(root/'pdms.npz') as data:
        for key, values in [('tokens', tokens), ('logs', logs), ('selected', sel)]:
            np.testing.assert_array_equal(data[key], values)
        scores = data['metrics'][:, 6]
    assert abs(scores.mean()-pdms['mean']['score']) < 1e-12
    assert abs(ade.mean()-pdms['ade']) < 1e-12
    method = f'v4_epoch_{ep}'
    out.mkdir(parents=True, exist_ok=True)
    dest = out/'predictions.npz'
    with dest.open('xb') as f:
        np.savez(f, tokens=tokens, logs=logs, methods=[method], poses=poses[:,None],
                 ade=ade[:,None], pdms=scores[:,None], selected=sel[:,None])
    immutable_json(out/'frozen.json', dict(methods=[method], input={method:dict(lock=lock, pdms=pdms)},
                  best_epoch=best, last_epoch=last, frames=len(tokens), logs=len(set(logs)),
                  selection='default', predictions_sha256=digest(dest), val_sha256=digest(args.val),
                  source=digest(__file__)))
    print('Frozen', method, len(tokens), len(set(logs)), float(scores.mean()))


def compare(args):
    out, baseline = args.out, args.baseline
    frozen = read(out/'frozen.json')
    val = read(args.val)
    best = max(val['official'], key=lambda x: x['health']['selected'])
    assert best['epoch'] == frozen['best_epoch'] == val['best_epoch']
    assert frozen['last_epoch'] == 12 and frozen['val_sha256'] == digest(args.val)
    available = {f"v4_epoch_{k}" for k in (12,best['epoch'])}
    assert set(frozen['methods']) == set(frozen['input']) <= available
    assert len(frozen['methods']) == len(set(frozen['methods'])) > 0
    export = out
    if 'source' in frozen:
        assert frozen['source'] == digest(__file__)
        export = out.parent
    protocol = read(out/'protocol.json')
    prior_protocol = read(baseline/'protocol.json')
    assert protocol['cache'] == prior_protocol['cache'] and protocol['source'] == prior_protocol['source']
    verified = read(out/'verified.json')
    reference = read(out/'reference/verified.json')
    assert verified['binding'] == reference['binding'] == identity(protocol)
    assert reference['passed'] and len(reference['pairs']) == 4
    assert verified['frames'] == 12146 and verified['logs'] == 136
    assert protocol['predictions'] == digest(out/'predictions.npz') == frozen['predictions_sha256']
    assert protocol['frozen'] == digest(out/'frozen.json')
    with np.load(out/'predictions.npz') as data:
        pred = dict(data)
    tokens, logs = pred['tokens'], pred['logs']
    indices = {t:i for i,t in enumerate(tokens)}
    assert len(indices) == len(tokens) == 12146 and len(set(logs)) == 136
    assert verified['pdm_calls'] == sum(len({p.tobytes() for p in poses}) for poses in pred['poses'])
    assert pred['methods'].tolist() == frozen['methods'] == protocol['methods']
    assert pred['poses'].shape == (12146,len(frozen['methods']),8,3) and np.isfinite(pred['poses']).all()
    unique, group = np.unique(logs,return_inverse=True)
    group = group.ravel()
    sample = np.random.default_rng(0).integers(len(unique), size=(5000,len(unique)))
    count = np.bincount(group)[sample].sum(1)
    methods, stats, scores, comparisons = [], {}, {}, {}
    prior = read(baseline/'verified.json')
    assert prior['binding'] == identity(prior_protocol)
    with (baseline/'summary.csv').open() as f:
        methods.extend(csv.DictReader(f))
    for entry in methods:
        name = entry['model']
        path = baseline/(name+'.csv')
        assert digest(path) == prior['results'][name]['sha256']
        rows = load_rows(path,tokens)
        np.testing.assert_array_equal([r['log_name'] for r in rows],logs)
        scores[name] = np.array([float(r['EPDMS']) for r in rows])
        assert abs(scores[name].mean()-float(entry['EPDMS'])) < 1e-12
    for j, key in enumerate(frozen['methods']):
        path = out/(key+'.csv')
        record = verified['results'][key]
        assert digest(path) == record['sha256']
        rows = load_rows(path,tokens)
        data, summary, loss, times = check_rows(rows,pred,j)
        assert record['zeros'] == summary['zero_count'] and summary['ec_pairs'] == record['pairs'] == 10040
        assert all(abs(record['mean'][k]-summary[k]) < 1e-12 for k in NAMES)
        info = frozen['input'][key]
        ep = info['lock']['epoch']
        assert key == f'v4_epoch_{ep}' and digest(export/f'epoch_{ep}/lock.json') == info['pdms']['lock']
        assert info['lock']['sha256'] == next(x['checkpoint_sha256'] for x in val['official'] if x['epoch']==ep)
        assert abs(info['pdms']['mean']['score']-summary['pdms_v1']) < 1e-12
        assert abs(info['pdms']['ade']-summary['ade_m']) < 1e-12
        ref = reference['reference'][key]
        errs = [ref['max_raw_error'], ref['max_state_error']]
        for log, (prev, now) in reference['pairs'].items():
            i = indices[now]
            assert rows[i]['previous_token'] == prev and logs[i] == log
            expected = [ref['second_frames'][now][k] for k in NAMES]
            errs.append(float(np.abs(data[i] - expected).max()))
        assert np.isfinite(errs).all() and max(errs)<1e-12
        stats[key] = dict(**summary, agent_max_error=max(errs), losses=loss, pdms=info['pdms']['mean'])
        methods.append(dict(model=key,config=Path(info['lock']['config']).name,**summary))
        for other, values in scores.items():
            delta = data[:,-1]-values
            diff = np.bincount(group,weights=delta)[sample].sum(1)/count
            comparisons[key+'-'+other] = dict(mean=float(delta.mean()),ci95=np.quantile(diff,[.025,.975]).tolist(),
                    wins=int((delta>1e-9).sum()),ties=int((np.abs(delta)<=1e-9).sum()),losses=int((delta< -1e-9).sum()))
        scores[key] = data[:,-1]
    with (out/'summary.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=methods[0].keys())
        writer.writeheader()
        writer.writerows(methods)
    atomic_json(out/'summary.json',dict(split='navtest',best_epoch=best['epoch'],last_epoch=12,
                frames=len(tokens),logs=len(unique),methods=stats,paired_log_bootstrap=comparisons,
                seed=0,draws=len(sample),protocol=identity(protocol),prior=identity(prior_protocol),
                source=digest(__file__),table=digest(out/'summary.csv')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Audit requires Python assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-epoch',type=int)
    for arg in ('out','val','baseline'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    if args.freeze_epoch is not None:
        freeze_epoch(args)
    else:
        compare(args)
