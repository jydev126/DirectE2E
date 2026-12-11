"""One authorized Stage 3 run: train, select full-val EMA, test once, official verify."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from env.e2e.listwise_cache import atomic_json, digest, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('work_dirs/e2e/navsim_depth_listwise_scorer'))
    args = parser.parse_args()
    release = args.root / 'stage2_gate/release.json'
    passed = read(release)
    if not passed['passed']:
        raise RuntimeError('Stage 2 did not pass; Stage 3 prohibited')
    out = args.root / 'stage3_train'
    out.mkdir(parents=True, exist_ok=True)
    # Prevent accidental second training/test run or truncation of an existing run.
    with (out / 'started.lock').open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    final = Path('eval_results/e2e/navsim_depth_listwise_scorer/navtest')
    state = dict(status='running', stage='training', pid=os.getpid(), started_unix=time.time(),
                 release_sha256=digest(release), source_sha256=digest(__file__))
    atomic_json(out / 'pipeline_status.json', state)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    launch = ['bash', 'env/navsim/launch_v2a.sh', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4', '-m']

    def run(command, log_name):
        with (out / log_name).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)

    try:
        run(launch + ['env.e2e.train_navsim_listwise', '--out', str(out), '--stage', 'train', '--release', str(release)], 'train.log')
        state.update(stage='locked_navtest', training_finished_unix=time.time())
        atomic_json(out / 'pipeline_status.json', state)
        run(launch + ['env.e2e.evaluate_navsim_listwise_test', '--training', str(out), '--release', str(release), '--out', str(final)], 'navtest.log')
        state.update(stage='official_top1_verification', inference_finished_unix=time.time())
        atomic_json(out / 'pipeline_status.json', state)
        env['CUDA_VISIBLE_DEVICES'] = ''
        run([sys.executable, '-m', 'env.e2e.navsim_scorer_experiments', 'verify',
             '--test', 'eval_results/e2e/navsim_depth_scorer/depth_all64.npz',
             '--choices', str(final / 'choices.npz'), '--key', 'selected',
             '--cache-dir', 'work_dirs/navsim/metric_cache/navtest', '--out', str(final / 'official'), '--workers', '24'], 'official.log')
        verified = read(final / 'official/verified.json')
        if verified['samples'] != 12146 or verified['max_table_error'] >= 1e-6:
            raise RuntimeError('Final official top-1 cross-check failed the strict 1e-6 gate')
        state.update(stage='report')
        atomic_json(out / 'pipeline_status.json', state)
        run([sys.executable, '-m', 'env.e2e.report_navsim_listwise', '--root', str(args.root), '--test', str(final)], 'report.log')
        state.update(status='complete', stage='complete', finished_unix=time.time())
        atomic_json(out / 'pipeline_status.json', state)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), failed_unix=time.time())
        atomic_json(out / 'pipeline_status.json', state)
        raise


if __name__ == '__main__':
    main()
