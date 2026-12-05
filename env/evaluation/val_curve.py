"""Evaluate selected checkpoints with content-bound, revalidated caches."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import ROOT, atomic_json, bind_identity, code_identity, digest, load_config, resolve


def summarize(folder, world_size, label):
    """Revalidate every prediction, including on cache reuse."""
    rows, metadata = [], []
    for rank in range(world_size):
        meta = json.loads((folder / f'rank{rank}.meta.json').read_text())
        with (folder / f'rank{rank}.jsonl').open() as stream:
            part = [json.loads(line) for line in stream]
        assert meta['rank'] == rank and meta['world_size'] == world_size
        assert len(part) == len(meta['expected']) > 0
        assert [r['index'] for r in part] == [r['index'] for r in meta['expected']]
        for actual, reference in zip(part, meta['expected']):
            assert all(actual[key] == reference[key] for key in reference)
            assert bool(actual['metrics']['fut_valid_flag']) == all(actual['valid_mask'])
            for key in ('pred', 'gt', 'pred_global'):
                assert all(math.isfinite(v) for point in actual[key] for v in point)
        metadata.append(meta)
        rows.extend(part)
    rows.sort(key=lambda r: r['index'])
    assert len({r['index'] for r in rows}) == len(rows)
    assert len({r['token'] for r in rows}) == len(rows)
    for key in ('dataset_frames', 'dataset_scenes', 'limit'):
        assert len({m[key] for m in metadata}) == 1
    full = metadata[0]['limit'] == 0
    if full:
        assert [r['index'] for r in rows] == list(range(metadata[0]['dataset_frames']))
        assert len({r['scene_token'] for r in rows}) == metadata[0]['dataset_scenes']
    scene_owner = {}
    for meta in metadata:
        for sample in meta['expected']:
            assert scene_owner.setdefault(sample['scene_token'], meta['rank']) == meta['rank']
    complete = [r for r in rows if r['metrics']['fut_valid_flag']]
    losses = [r['val_loss_plan_reg'] for r in rows]
    assert all(math.isfinite(v) and v >= 0 for v in losses)
    result = dict(label=label, full_dataset=full, frames=len(rows), scenes=len(scene_owner),
                  valid_frames=len(complete), val_loss=statistics.mean(losses),
                  val_loss_complete=statistics.mean(r['val_loss_plan_reg'] for r in complete) if complete else None)
    for metric, key, scale in (('L2', 'plan_L2', 1), ('CR', 'plan_obj_box_col', 100),
                               ('CCR', 'plan_obj_box_col_plus', 100)):
        vals = []
        for h in (1, 2, 3):
            values = [r['metrics'][f'{key}_{h}s'] for r in complete]
            assert all(math.isfinite(v) and v >= 0 for v in values)
            assert metric == 'L2' or all(v <= 1 for v in values)
            value = statistics.mean(values) * scale if values else None
            result[f'{metric}_{h}s'] = value
            vals.append(value)
        result[f'{metric}_avg'] = statistics.mean(vals) if complete else None
    return result


def run_ranks(folder, config, checkpoint, devices, workers, limit, preflight=False):
    folder.mkdir(parents=True, exist_ok=True)
    processes, logs = [], []
    try:
        for rank, device in enumerate(devices[:1] if preflight else devices):
            # Only incomplete outputs with a matching parent identity reach here.
            for suffix in ('jsonl', 'meta.json'):
                (folder / f'rank{rank}.{suffix}').unlink(missing_ok=True)
            log = (folder / f'rank{rank}.log').open('w')
            logs.append(log)
            cmd = [sys.executable, '-W', 'ignore', str(ROOT / 'env/evaluation/infer.py'),
                   '--config', str(config), '--checkpoint', str(checkpoint), '--out', str(folder),
                   '--rank', str(rank), '--world-size', str(len(devices)), '--workers', str(workers),
                   '--limit', str(limit)]
            processes.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        while True:
            codes = [p.poll() for p in processes]
            if any(c is not None and c != 0 for c in codes):
                raise RuntimeError(f'Inference failed ({codes}); see {folder}')
            if all(c == 0 for c in codes):
                return
            time.sleep(1)
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        for stream in logs:
            stream.close()


def artifact_hashes(folder, world_size):
    return {f'rank{rank}.{suffix}': digest(folder / f'rank{rank}.{suffix}')
            for rank in range(world_size) for suffix in ('jsonl', 'meta.json')}


def chart(summaries, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, key, title in zip(axes.flat, ('val_loss', 'L2_avg', 'CR_avg', 'CCR_avg'),
                              ('Validation regression loss', 'L2 (m)', 'Collision (%)', 'Curb collision (%)')):
        ax.plot(range(len(summaries)), [r[key] for r in summaries], 'o-')
        ax.set(title=title, xticks=range(len(summaries)), xticklabels=[r['label'] for r in summaries])
        ax.tick_params(axis='x', labelrotation=45)
        ax.grid(alpha=.2)
    fig.suptitle('Full dataset' if all(r['full_dataset'] for r in summaries) else 'Subset diagnostic — not full validation')
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=resolve, required=True)
    parser.add_argument('--checkpoints', type=resolve, nargs='+', required=True)
    parser.add_argument('--labels', nargs='+')
    parser.add_argument('--out', type=resolve, required=True)
    parser.add_argument('--gpus', required=True, help='Visible device IDs to use for evaluation')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='Frames per rank; 0 means full split')
    parser.add_argument('--cfg-options', nargs='+', default=[])
    parser.add_argument('--no-chart', action='store_true')
    args = parser.parse_args()
    devices = args.gpus.split(',')
    labels = args.labels or [p.stem for p in args.checkpoints]
    if len(labels) != len(args.checkpoints) or len(set(labels)) != len(labels):
        parser.error('Provide exactly one unique label per checkpoint')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', label) for label in labels):
        parser.error('Labels must be simple directory names')
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        parser.error('--gpus must be distinct device numbers')
    if args.workers < 0 or args.limit < 0:
        parser.error('workers/limit must be nonnegative')
    for path in (args.config, *args.checkpoints):
        if not path.is_file():
            parser.error(f'File missing: {path}')
    if not args.out.is_relative_to(ROOT / 'eval_results'):
        parser.error('--out must be inside this project/eval_results')
    os.chdir(ROOT)
    cfg = load_config(args.config, args.cfg_options)
    text = cfg.pretty_text
    annotations = Path(cfg.data.test.ann_file).resolve()
    inputs = [annotations]
    if cfg.data.test.get('serialized_infos', False):
        inputs = [annotations.with_suffix('.records'), annotations.with_suffix('.record_index.npz')]
    code = code_identity()
    identity = dict(schema=1, config_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    code=code['files'], annotations={str(p): digest(p) for p in inputs},
                    world_size=len(devices), limit=args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / 'active'
    lock.mkdir()
    status = 1
    try:
        bind_identity(args.out, identity)
        config = args.out / 'resolved_config.py'
        config.write_text(text)
        summaries = []
        for label, checkpoint in zip(labels, args.checkpoints):
            folder = args.out / label
            folder.mkdir(exist_ok=True)
            job_identity = dict(identity, checkpoint_sha256=digest(checkpoint))
            bind_identity(folder, job_identity)
            marker = folder / 'complete.json'
            if marker.exists():
                previous = json.loads(marker.read_text())
                if previous['artifacts'] != artifact_hashes(folder, len(devices)):
                    raise ValueError(f'Cached predictions changed or are incomplete: {folder}')
                summary = summarize(folder, len(devices), label)
                if previous['summary'] != summary:
                    raise ValueError(f'Cached summary mismatch: {folder}')
                print('CACHE VERIFIED', label, flush=True)
            else:
                if args.limit == 0:
                    run_ranks(folder / 'preflight', config, checkpoint, devices, 0, 2, preflight=True)
                run_ranks(folder, config, checkpoint, devices, args.workers, args.limit)
                summary = summarize(folder, len(devices), label)
                atomic_json(marker, {'artifacts': artifact_hashes(folder, len(devices)), 'summary': summary,
                                     'checkpoint_path': str(checkpoint), 'git_head_for_reference': code['git_head_for_reference']})
            atomic_json(folder / 'curve_summary.json', summary)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
        atomic_json(args.out / 'summaries.json', summaries)
        with (args.out / 'epoch_val.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        if not args.no_chart:
            chart(summaries, args.out / 'validation.png')
        status = 0
    finally:
        atomic_json(args.out / 'exit_status.json', {'exit_code': status})
        lock.rmdir()


if __name__ == '__main__':
    main()
