"""V4-A promotion policy. Stdlib only so it can also audit the downloaded evidence."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import tempfile

WORK = Path('work_dirs/e2e/navsim_v4a')
AUTO = WORK/'auto'
V4_RELEASE = WORK.parent/'navsim_v4_kinematic/gate_b/release.json'
ORIGINAL = WORK/'gate'
A, B = 'frozen', 'stage4_detach_depth'
SUFFIX = {A: 'frozen', B: 'stage4'}
BASE = {'summary.json': '68d33035791632e84467a846e66d2070061bed69b9a6649b52a5d661aeee44e6',
        'iterations.jsonl': 'af21f74133b807a28dec0dae1c7fc2a6447f68ee44313c0c29b560fa808791ca',
        'release.json': '87bcbb63d986c3adf8fc57b8aacaed1ad5e851529d0aa20f5952e828f574aef0'}
KEYS = ('depth', 'rec', 'road', 'veh', 'smooth', 'scorer')
STOP = AUTO/'automatic_stop'
REVIEWED_SUMMARY = '0d7037fc208f43f537a7a4256d5c63900921e53de9fcf06887a53445ba9fb347'
REVIEWED_DECISION = '52ff60c3086f18f66b8043f155b4157f9551627f118dba9b5e72f726e19cf1d8'
REVIEWED_RELEASE = '67be8b003cfb35388bf871b87098a161b102d857bb507b157c796baa6013e1a8'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, text, previous=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        if previous is not None and path.read_text() != previous:
            raise RuntimeError(f'Concurrent edit of {path}')
        tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def protected():
    if sha(V4_RELEASE) != '2d194bf78b793583419a8056ffcc5a32657fd96cebb287eac93d55f2d10f8987':
        raise RuntimeError('V4 release changed')
    expected = read(V4_RELEASE)['source_sha256']
    if len(expected) != 35 or any(sha(p) != s for p, s in expected.items()):
        raise RuntimeError('V4 source verification failed')
    original = {str(p.relative_to(ORIGINAL)): sha(p) for p in sorted(ORIGINAL.rglob('*'))
                if p.is_file() and p != ORIGINAL/'grad_attribution.json'}
    if any(original.get(k) != v for k, v in BASE.items()):
        raise RuntimeError('Trainable reference gate changed')
    for i, proof in enumerate(read(ORIGINAL/'summary.json')['per_rank']):
        if read(ORIGINAL/f'rank_{i}.json') != proof:
            raise RuntimeError('Reference rank evidence changed')
    return dict(v4_files=len(expected), release=sha(V4_RELEASE), gate=original)


def gate(mode):
    return WORK/('gate_'+SUFFIX[mode])


def root(mode):
    return Path(str(WORK)+'_'+SUFFIX[mode])


def evaluation(mode):
    return Path('eval_results/e2e')/root(mode).name


def finite(x):
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite(v) for v in x)
    return not isinstance(x, float) or math.isfinite(x)


def decide(mode, rows, ranks, oom=False):
    """Use full precision and the maximum displacement over the entire 32-frame batch."""
    if mode not in SUFFIX:
        raise ValueError(mode)
    stable = (not oom and [r['update'] for r in rows] == list(range(1, 101))
              and len(ranks) == 4 and finite([rows, ranks])
              and all(r['finite'] and not r.get('oom') for r in rows))
    if not stable:
        return dict(mode=mode, passed=False, action='stop', failed=[1], checks={'1': False},
                    reason='Incomplete, nonfinite or OOM', updates=len(rows))
    total = [r['total'] for r in rows]
    depth = [r['losses']['depth'] for r in rows]
    t1, t2 = st.fmean(total[:20]), st.fmean(total[-20:])
    d1, d2 = st.fmean(depth[:20]), st.fmean(depth[-20:])
    blind = {k: max(d['blind'][k]['max_l2_m'] for d in ranks) for k in ('front', 'all')}
    checks = {'1': True, '2': t2 < t1 and t2 <= 40.70, '3': d2 < d1 and d2 <= 6.14,
              '4': blind['front'] >= 1. and blind['all'] >= 5.}
    failed = [int(i) for i, ok in checks.items() if not ok]
    action = 'train' if not failed else 'stop'
    if failed and mode == A and set(failed) <= {2, 3}:
        action = 'try_stage4'
    return dict(mode=mode, passed=not failed, checks=checks, action=action, failed=failed, updates=100,
                total=[t1, t2], depth=[d1, d2], max_l2_m=blind,
                limits=dict(total=40.70, depth=6.14, front=1., all=5.))


def evidence(mode):
    path = gate(mode)
    rows = [json.loads(s) for s in (path/'iterations.jsonl').read_text().splitlines()]
    ranks = [read(path/f'rank_{i}.json') for i in range(4)]
    summary = read(path/'summary.json')
    decision = decide(mode, rows, ranks)
    if (decision != summary['decision'] or ranks != summary['per_rank']
            or summary['log_sha256'] != sha(path/'iterations.jsonl')
            or any(set(r['losses']) != set(KEYS) for r in rows)):
        raise RuntimeError('Gate summary mismatch')
    for i, d in enumerate(ranks):
        base = read(ORIGINAL/f'rank_{i}.json')
        if (d['physical'] != 4+i or not d['physical_guard'] or d['uuid'] != base['uuid']
                or d['backend'] != 'gloo' or not d['deterministic'] or not d['tf32']
                or d['indices'] != base['indices'] or len(d['indices']) != 800):
            raise RuntimeError('Different gate hardware or train order')
    return dict(**decision, summary_sha256=sha(path/'summary.json'), release_sha256=sha(path/'release.json'))


def reviewed_frozen():
    """The user's one-time exception is bound to the original failed gate, not a lower threshold."""
    result = evidence(A)
    if (result['summary_sha256'] != REVIEWED_SUMMARY or result['release_sha256'] != REVIEWED_RELEASE
            or result['failed'] != [4] or result['action'] != 'stop' or result['max_l2_m']['front'] < 1.
            or sha(STOP/'decision.json') != REVIEWED_DECISION
            or read(STOP/'decision.json') != dict(gates=[result], selected=None)):
        raise ValueError('The manual review covers only the specified frozen gate')
    summary = read(gate(A)/'summary.json')
    base = read(ORIGINAL/'summary.json')
    changed = sum(r['blind']['all']['changed'] for r in summary['per_rank'])
    if changed != 10 or summary['blind_frames'] != 32 or protected() != read(AUTO/'protected.json'):
        raise ValueError('Manual review evidence mismatch')
    review = dict(approved=True, approved_by='user', date='2026-12-16', condition=4,
                  metric='all.max_l2_m', threshold_m=5., observed_m=result['max_l2_m']['all'],
                  changed=changed, frames=32, original_decision_sha256=REVIEWED_DECISION,
                  gate_sha256=REVIEWED_SUMMARY, backend='nccl', exclusive=True, allow_stage4=False,
                  config='configs/e2e/navsim_v4a_frozen.json',
                  reference_total=base['total']['last20'], reference_depth=base['trends']['depth']['last20'],
                  peak_allocated_gib=summary['peak_allocated_gib'],
                  reduction_percent=100*(1-summary['peak_allocated_gib']/base['peak_allocated_gib']),
                  reason='2026-12-16 用户人工放行方案 A 的条件 4。全摄置黑使 10/32 帧改选轨，'
                         '最大偏移 4.7044 m，足以确认视觉支路参与选轨。末窗总损失 38.8090 对 38.7668，'
                         '深度损失 5.6838 对 5.6829，均与未冻结组持平。峰值分配显存降至 10.70 GiB，'
                         '减少 82.94%。保留 5.0 m 原阈值及自动判定，仅本次直接放行 A，不运行 B。')
    return dict(gates=[result], selected=A, action='train', manual_override=review)


def record_review():
    decision = reviewed_frozen()
    path = AUTO/'decision.json'
    if read(path) != decision:
        if sha(path) != REVIEWED_DECISION:
            raise ValueError('Unexpected decision, refusing to replace it')
        save(path, decision)
    return check_selection(A)


def verify_training_code(code):
    """Keep the gate release immutable and bind a separate NCCL launcher release."""
    original = read(gate(A)/'release.json')['code']
    allowed = {f'env/e2e/{name}' for name in (
        'v4a_auto_pipeline.sh', 'v4a_devices.py', 'v4a_train.py', 'v4a_pipeline.py',
        'v4a_policy.py', 'test_v4a_policy.py', 'v4a_report.py')}
    if (original != read(AUTO/'sources.json') or original.keys() != code.keys()
            or any(code[k] != v for k, v in original.items() if k not in allowed)
            or any(sha(k) != v for k, v in code.items())):
        raise RuntimeError('Source drift outside the reviewed launch and reporting changes')


def check_selection(mode):
    decision = read(AUTO/'decision.json')
    if 'manual_override' in decision:
        if mode != A or decision != reviewed_frozen():
            raise RuntimeError('Invalid manual selection')
        return decision
    routes = [evidence(A)]
    if routes[0]['action'] == 'try_stage4':
        routes.append(evidence(B))
    if (routes != decision['gates'] or decision['selected'] != mode or routes[-1]['mode'] != mode
            or routes[-1]['action'] != 'train' or not routes[-1]['passed']):
        raise RuntimeError('Training requires a recorded, passing decision')
    if read(AUTO/'protected.json') != protected():
        raise RuntimeError('Protected evidence changed')
    return decision
