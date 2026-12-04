_base_ = './bev_planner.py'

# Same global batch=32 and same iteration schedule as 8x4 paper config.
num_gpus = 4
samples_per_gpu = 8
num_iters_per_epoch = 28130 // (num_gpus * samples_per_gpu)
num_epochs = 12
data = dict(samples_per_gpu=samples_per_gpu, workers_per_gpu=4)
runner = dict(type='IterBasedRunner', max_iters=num_epochs * num_iters_per_epoch)
checkpoint_config = dict(interval=num_iters_per_epoch)
evaluation = dict(interval=num_epochs * num_iters_per_epoch)
log_config = dict(interval=10, hooks=[
    dict(type='TextLoggerHook'),
    dict(type='TensorboardLoggerHook', log_dir=None),
])
# Do not change model/loss/LR/sync BN/EMA/temporal schedule.
