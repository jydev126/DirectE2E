"""Launch the selected configuration, with explicit output and optional weights."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from runtime import ROOT, atomic_json, code_identity, configure_training_batch, digest, load_config, resolve, snapshot_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=resolve, required=True)
    parser.add_argument('--work-dir', type=resolve, required=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--resume-from', type=resolve, help='Restore model, optimizer and iteration')
    weights.add_argument('--load-from', type=resolve, help='Initialize model weights only')
    parser.add_argument('--ema-checkpoint', type=resolve, help='Matching EMA for resume; omit to reset EMA explicitly')
    parser.add_argument('--gpus', required=True, help='Visible device IDs, e.g. 0 or 0,1; no fixed device count')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Exactly two iterations, no validation; use a small dataset config')
    parser.add_argument('--cfg-options', nargs='+', default=[])
    parser.add_argument('--dry-run', action='store_true', help='Validate and print the command without training')
    args = parser.parse_args()
    devices = args.gpus.split(',')
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        parser.error('--gpus must be distinct comma-separated device numbers')
    if not args.work_dir.is_relative_to(ROOT / 'work_dirs'):
        parser.error('--work-dir must be inside this project/work_dirs')
    for path in (args.config, args.resume_from, args.load_from, args.ema_checkpoint):
        if path is not None and not path.is_file():
            parser.error(f'File missing: {path}')
    if args.ema_checkpoint and not args.resume_from:
        parser.error('--ema-checkpoint requires --resume-from')
    os.chdir(ROOT)
    cfg = load_config(args.config, args.cfg_options)
    try:
        configure_training_batch(cfg, len(devices))
    except ValueError as error:
        parser.error(str(error))
    print(f'Batch: {len(devices)} devices x {cfg.data.samples_per_gpu} samples; '
          f'max_iters={cfg.runner.max_iters}', flush=True)
    if cfg.get('resume_from') or cfg.get('load_from'):
        parser.error('Select weights with --resume-from/--load-from; remove weight selection from config')
    cfg.resume_from = str(args.resume_from) if args.resume_from else None
    cfg.load_from = str(args.load_from) if args.load_from else None
    cfg.auto_resume = False
    if args.smoke:
        if args.resume_from:
            parser.error('--smoke starts a fresh two-step run; do not combine with --resume-from')
        cfg.runner.max_iters = 2
        cfg.checkpoint_config.interval = 2
        cfg.log_config.interval = 1
        cfg.data.workers_per_gpu = 0
        args.no_validate = True
    for hook in cfg.get('custom_hooks', []):
        if hook['type'] == 'MEGVIIEMAHook':
            hook['resume'] = str(args.ema_checkpoint) if args.ema_checkpoint else None
            hook['resume_updates'] = bool(args.resume_from)
    if args.resume_from:
        cfg.resume_sampler_progress = True
        if args.ema_checkpoint:
            import torch
            raw = torch.load(args.resume_from, map_location='cpu', weights_only=False)
            ema = torch.load(args.ema_checkpoint, map_location='cpu', weights_only=False)
            step = raw.get('meta', {}).get('iter', raw.get('iter'))
            if step is None or ema.get('iter') != step:
                parser.error('EMA and raw checkpoint completed iterations do not match')
            del raw, ema
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.dry_run and any(args.work_dir.glob('attempt_*')) and not args.resume_from:
            parser.error('Existing run: choose a new work directory or an explicit resume checkpoint')
        attempt = args.work_dir / ('dry_run' if args.dry_run else f'attempt_{time.time_ns()}')
        attempt.mkdir(exist_ok=args.dry_run)
        config = attempt / 'resolved_config.py'
        config_hash = snapshot_config(cfg, config)
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   f'--nproc_per_node={len(devices)}', str(ROOT / 'tools/train.py'), str(config),
                   '--launcher', 'pytorch', '--seed', str(args.seed), '--work-dir', str(args.work_dir)]
        if args.no_validate:
            command.append('--no-validate')
        atomic_json(attempt / 'provenance.json', {
            'config': str(args.config), 'resolved_config_sha256': config_hash,
            'weights': {name: {'path': str(path), 'sha256': digest(path)}
                        for name, path in [('resume', args.resume_from), ('load', args.load_from), ('ema', args.ema_checkpoint)] if path},
            'code': code_identity(), 'command': command, 'gpus': devices,
            'ema_reset_on_resume': bool(args.resume_from and not args.ema_checkpoint), 'dry_run': args.dry_run})
        print('Command:', ' '.join(command), flush=True)
        if args.dry_run:
            return
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONUNBUFFERED='1',
                           TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
        status = 1
        try:
            with (attempt / 'launcher.log').open('w') as log:
                status = subprocess.call(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        finally:
            atomic_json(attempt / 'exit_status.json', {'exit_code': status})
        raise SystemExit(status)


if __name__ == '__main__':
    main()
