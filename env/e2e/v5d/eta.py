"""One-shot projection from the first 100 official updates. Never polls or controls training."""
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo


def estimate(work, score_root):
    with (work/'train/iterations.jsonl').open() as stream:
        rows = [json.loads(next(stream)) for _ in range(100)]
    if any(r['step'] != i or r['epoch'] != 1 or not r['finite'] for i, r in enumerate(rows, 1)):
        raise ValueError('Need exactly the first 100 healthy official updates')
    times = [b['seconds']-a['seconds'] for a, b in zip(rows[9:99], rows[10:])]
    if min(times) <= 0:
        raise ValueError('Invalid clock')
    with (work/'gate/summary.json').open() as stream:
        gate = json.load(stream)
    assert gate['passed'] and gate['steps'] == 100
    # Same validation function, metric cache and 44-way CPU scorer as V5-C.
    history = []
    for folder in score_root.glob('epoch_*'):
        end = folder/'metrics.json'
        if end.is_file():
            seconds = end.stat().st_mtime-(folder/'config.json').stat().st_mtime
            if seconds > 0:
                history.append(seconds)
    score = median(history)
    val_batch = max(p['validation_batch_s'] for p in gate['devices'])
    inference = 569*val_batch
    per_step = sum(times)/len(times)
    stamp = rows[-1]['unix']
    zone = ZoneInfo('Asia/Shanghai')
    def local(ts):
        return datetime.fromtimestamp(ts, zone).isoformat(timespec='seconds')
    result = dict(at_step=100, first=rows[0], last=rows[-1], step_100=local(stamp),
                  mean_step=per_step, median_step=median(times), val_inference=inference,
                  cpu_score=score, cpu_samples=len(history), epochs=[])
    for epoch in range(1, 13):
        train_end = stamp + (2660*epoch-100)*per_step+(epoch-1)*(inference+score)
        result['epochs'].append(dict(epoch=epoch, training=local(train_end),
                                     validation=local(train_end+inference+score)))
    return result


if __name__ == '__main__':
    root = Path('work_dirs/e2e')
    print(json.dumps(estimate(root/'navsim_v5d_surf_field', root/'navsim_v5c_scratch/train/val'), indent=2))
