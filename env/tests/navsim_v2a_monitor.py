"""Four-rank CPU fault injection; checks collective exit and actual TensorBoard events."""
import argparse
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from env.navsim.training_monitor import TrainingMonitor,TrainingStopped,TRAIN_PARTS,VAL_PARTS,trajectory_distance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--case',choices=('nan','inf','progress'),required=True)
    args=parser.parse_args()
    rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE'])
    dist.init_process_group('gloo')
    if rank==0: args.out.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    monitor=TrainingMonitor(args.out,torch.device('cpu'),rank,world)
    assert (monitor.writer is not None)==(rank==0)
    monitor.check_finite(torch.tensor(1.),1,1)
    values=dict(loss_total=3.,**{name:1. for name in TRAIN_PARTS})
    monitor.training(19,values,8.,.8,[1e-5,2e-6])
    monitor.training(20,values,8.,.8,[1e-5,2e-6])
    # A distance-weighted aggregate, rather than a mean of per-example ratios.
    gt=torch.tensor([[[1.,0.],[2.,0.]],[[3.,0.],[6.,0.]]])
    prediction=torch.tensor([[[0.,0.],[0.,0.]],[[3.,0.],[6.,0.]]])
    assert float(trajectory_distance(prediction)/trajectory_distance(gt))==.75
    stopped=False
    try:
        if args.case in ('nan','inf'):
            monitor.check_finite(torch.tensor(float(args.case) if rank==2 else 1.),21,1)
        else:
            metrics={name:1. for name in VAL_PARTS}; metrics.update(samples=8,progress_ratio=.1)
            monitor.validation(metrics,20,1)  # Low progress at epoch one does not stop.
            metrics['progress_ratio']=.60
            monitor.validation(metrics,40,2)  # Exactly .60 is allowed.
            metrics['progress_ratio']=.59
            monitor.validation(metrics,60,2)
    except TrainingStopped:
        stopped=True
    assert stopped and not dist.is_initialized()
    (args.out/f'rank{rank}_exited.json').write_text(json.dumps({'rank':rank,'stopped':stopped})+'\n')
    if rank==0:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        files=list((args.out/'tb').glob('events.out.tfevents.*')); assert len(files)==1
        events=EventAccumulator(str(args.out/'tb')).Reload()
        for name in ('loss_total',*TRAIN_PARTS,'grad_norm_pre_clip','progress_ratio','lr_head','lr_backbone'):
            assert [x.step for x in events.Scalars('train/'+name)]==[20]
        status=json.loads((args.out/'stop_status.json').read_text())
        if args.case=='progress':
            assert status['reason']=='validation_progress_below_0.60' and status['epoch']==2
            for name in VAL_PARTS: assert len(events.Scalars('val/'+name))==3
        else:
            assert status['reason']=='nonfinite_loss' and status['details']['first_bad_rank']==2
            assert events.Scalars('health/is_finite')[-1].value==0
        print(json.dumps(dict(case=args.case,passed=True,world=world,rank0_only_events=True)),flush=True)


if __name__=='__main__': main()
