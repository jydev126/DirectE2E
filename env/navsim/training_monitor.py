"""Rank-zero TensorBoard and collective fail-fast checks for V2-A training."""
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

TRAIN_PARTS = ('im_reg', 'im_cls', 'distill', 'coll', 'road', 'ddc', 'subscore', 'det', 'seg', 'depth')
VAL_PARTS = ('ade', 'fde', 'minade', 'progress_ratio', 'vehicle_iou', 'drivable_iou',
             'vehicle_center_recall', 'vehicle_speed_error')


class TrainingStopped(RuntimeError):
    pass


def trajectory_distance(xy):
    return torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1])).norm(dim=-1).sum()


class TrainingMonitor:
    def __init__(self, out, device, rank, world):
        self.out = Path(out)
        self.device, self.rank, self.world = device, rank, world
        self.writer = None
        if rank == 0:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.out / 'tb'), flush_secs=30)

    def check_finite(self, value, step, epoch, phase='loss'):
        # Every rank checks before backward, so a bad peer never leaves others in a reducer.
        first_bad = torch.where(torch.isfinite(value.detach()).all(),
                                torch.tensor(self.world, device=self.device, dtype=torch.int32),
                                torch.tensor(self.rank, device=self.device, dtype=torch.int32))
        if self.world > 1:
            dist.all_reduce(first_bad, op=dist.ReduceOp.MIN)
        if int(first_bad) < self.world:
            self.stop('nonfinite_' + phase, step, epoch, is_finite=False,
                      details={'first_bad_rank': int(first_bad), 'phase': phase})

    def stop(self, reason, step, epoch, is_finite=True, details=None):
        if self.rank == 0:
            status = dict(status='stopped', reason=reason, step=step, epoch=epoch,
                          is_finite=is_finite, timestamp_unix=time.time(), details=details or {})
            self.writer.add_scalar('health/is_finite', int(is_finite), step)
            self.writer.flush()
            path = self.out / 'stop_status.json'
            stage = path.with_suffix('.tmp')
            stage.write_text(json.dumps(status, indent=2, allow_nan=False) + '\n')
            stage.replace(path)
            self.close()
        if self.world > 1:
            dist.barrier()
            dist.destroy_process_group()
        raise TrainingStopped(reason)

    def training(self, step, values, grad_norm, progress_ratio, learning_rates):
        if self.writer is None or step % 20:
            return
        for name, value in values.items():
            self.writer.add_scalar('train/' + name, value, step)
        self.writer.add_scalar('train/grad_norm_pre_clip', grad_norm, step)
        self.writer.add_scalar('train/progress_ratio', progress_ratio, step)
        self.writer.add_scalar('train/lr_head', learning_rates[0], step)
        self.writer.add_scalar('train/lr_backbone', learning_rates[1], step)
        self.writer.add_scalar('health/is_finite', 1, step)
        if step == 100:
            self.writer.flush()  # Allow the one-time startup handoff to verify all five event steps.

    def validation(self, metrics, step, epoch):
        values = torch.tensor([metrics[name] for name in VAL_PARTS], device=self.device)
        self.check_finite(values, step, epoch, phase='validation')
        if self.writer is not None:
            for name in VAL_PARTS:
                self.writer.add_scalar('val/' + name, metrics[name], step)
            self.writer.flush()
        if epoch >= 2 and metrics['progress_ratio'] < .60:
            self.stop('validation_progress_below_0.60', step, epoch,
                      details={'progress_ratio': metrics['progress_ratio'], 'threshold': .60,
                               'validation_samples': metrics['samples']})

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
