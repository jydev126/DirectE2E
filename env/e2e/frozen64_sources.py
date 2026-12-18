"""Cross-check file provenance without re-scoring or loading a checkpoint."""
from pathlib import Path
import hashlib
import numpy as np
from env.e2e.listwise_cache import digest, identity, read, atomic_json
from env.e2e.v5b_val import merge_shards

OUT=Path('eval_results/e2e/frozen64')


if __name__=='__main__':
    p=read(OUT/'manifest.json')
    r=Path('eval_results/e2e/navsim_v5c_scratch/navtest')
    with np.load(r/'predictions.npz') as f:
        shards=merge_shards(r,f['tokens'])
        for k in ['score','selected','poses','candidates','z_safe','z_im']:
            ref=f[k]
            np.testing.assert_array_equal(ref.reshape(shards[k].shape),shards[k])
    for n,s in [('V4','v4'),('V5-C','v5c')]:
        assert digest('env/e2e/'+s+'_navtest.py')==p[n]['lock']['source']
        ck=Path(p[n]['checkpoint'])
        release=ck.parent/'release.json' if s=='v5c' else ck.parents[1]/'gate_b/release.json'
        assert digest(release)==p[n]['lock']['release']
    for i in range(4):
        assert read(r/f'rank_{i}.json')['binding']==identity(p['V5-C']['lock'])
    scorer=Path('env/navsim/eval_all64_pdms.py')
    # The concurrent replay project added an opt-in state return only.
    prior=scorer.read_text().replace('item, *, return_states=False','item').replace(
        '    if return_states:\n        return token, out, simulated[1:]\n','')
    old=p['V4']['v1_binding']['scorer']
    assert hashlib.sha256(prior.encode()).hexdigest()==old
    atomic_json(OUT/'source_check.json',dict(v5_shards=[read(r/f'rank_{i}.json')['sha256'] for i in range(4)],
        current_scorer=digest(scorer),original_scorer=old,only_optional_return_states=digest(scorer)!=old,
        releases_verified=True))
