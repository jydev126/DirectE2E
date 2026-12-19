"""Log-paired comparison of frozen P1 selections against P1 and V4 controls."""
from pathlib import Path
import numpy as np
from env.e2e.p1_ep8 import (AUDIT, OUT8, BASE, NAMES, WEIGHTS, MODES, digest, dump, load,
                            legacy_records, TRAIN)
from env.e2e.v4p1_eval import slices


def main():
    records = legacy_records()
    with np.load(OUT8/'candidates.npz') as f:
        v = dict(f)
    np.testing.assert_array_equal(v['tokens'], [r['token'] for r in records])
    data = np.load(AUDIT/'scores.npz')
    assert data['candidates_sha256'].item() == digest(OUT8/'candidates.npz')
    assert data['candidates_sha256'].item() == load(TRAIN/'early_stop.json')['selected']['candidates_sha256']
    np.testing.assert_array_equal(data['logs'], [r['log'] for r in records])
    v4 = Path(BASE['eval_dir'])/'epoch_8'
    assert digest(v4/'official.npz') == load(v4/'official.json')['sha256']
    ref = np.load(v4/'official.npz')
    picks = np.load('eval_results/e2e/p0_v4_audit/selections.npz')
    for f in (ref, data, picks):
        np.testing.assert_array_equal(f['tokens'], v['tokens'])
    for f in (ref, data):
        np.testing.assert_array_equal(f['names'], NAMES)
    np.testing.assert_array_equal(data['weights'], WEIGHTS)
    np.testing.assert_array_equal(data['modes'], list(MODES))
    logs, inv = np.unique(data['logs'], return_inverse=True)
    assert len(logs) == 214
    folds = picks['fold']
    assert len(set(zip(inv, folds))) == 214 and set(folds) == set(range(5))
    counts = np.random.default_rng(0).multinomial(214, np.full(214, 1/214), size=5000)
    denom = counts @ np.bincount(inv)
    rows = np.arange(len(inv))
    choices, scores = data['choices'], data['metrics']
    original = ref['metrics']
    metrics = {key: original[rows, picks[key]].astype(float)
               for key in ('A0', 'A4-deploy', 'A4-deploy-OOF')}
    labels = [f'{key}-{w:g}' for key in MODES for w in WEIGHTS]
    selections = dict(zip(labels, choices.T))
    metrics.update(zip(labels, scores.transpose(1, 0, 2)))
    winners = {}
    for key, indices in [('OOF', np.arange(len(labels))), ('OOF-no-progress', np.arange(0,len(labels),6))]:
        ids = [int(indices[scores[folds != i][:, indices, -1].mean(0).argmax()]) for i in range(5)]
        held = np.array(ids)[folds]
        winners[key] = [labels[i] for i in ids]
        selections[key] = choices[rows, held]
        metrics[key] = scores[rows, held]
    def paired(m, b):
        diff = (m[:, -1]-b[:, -1])*100
        samples = (counts @ np.bincount(inv, weights=diff))/denom
        return dict(pp=float(diff.mean()), ci=np.quantile(samples, [.025,.975]).tolist(),
                    rescued=int(((b[:, -1]==0)&(m[:, -1]>0)).sum()),
                    new_zero=int(((b[:, -1]>0)&(m[:, -1]==0)).sum()))
    still = v['D_GT'] <= 2
    assert still.sum() == 406 and (v['target_prog'][still] == 1).all()
    result = {}
    for key, m in metrics.items():
        out = result[key] = dict(all=dict(zip(NAMES, m.mean(0).tolist())),
                                 zero=(m==0).sum(0).tolist())
        if key not in selections:
            continue
        sel = selections[key]
        base = key.split('-')[0]+'-0' if key in labels else 'OOF-no-progress'
        out['paired'] = {b: paired(m, metrics[b]) for b in (base, 'raw-0', 'raw-0.1', 'A0', 'A4-deploy', 'A4-deploy-OOF')}
        out['changed'] = int((sel!=selections[base]).sum())
        out['slices'] = slices(v, sel)
        for name, mask in [('all', rows>=0), ('D_GT<=2m', still), ('D_GT>2m', ~still)]:
            item = out['slices'][name]
            item.update(zip(NAMES, m[mask].mean(0).tolist()))
            item['D_pred'] = float(v['D_pred'][rows, sel][mask].mean())
            item['changed'] = int((sel[mask]!=selections[base][mask]).sum())
        print(key, round(m[:,-1].mean(),6),out['zero'][-1],out['slices']['D_GT<=2m']['endpoint_over_2m'])
    dump(AUDIT/'summary.json', dict(winners=winners, results=result, modes=MODES,
                                    scores_sha256=digest(AUDIT/'scores.npz')))


if __name__ == '__main__':
    main()
