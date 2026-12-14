"""Short, full-network adaptation of the NAVSIM EMA to nuScenes train only."""
import copy
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.nuscenes_v4 import (Scenes, sensor_displacement, model_and_identity, move,
                                setup, verify_device_nodes, digest, options, read, save)
from env.e2e.train_nuscenes import _update_ema, _recalibrate_ema_bn
from env.e2e.v4_train import epoch_indices, rate
from env.navsim.training_monitor import TrainingMonitor, trajectory_distance
from mmdet3d.models.fbbev.planner_head.nuscenes_v4_losses import losses
from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling


def objective(net, model, x, y, weights):
    with DeterministicSampling():
        pred = net(x, return_details=True)
        raw = losses(pred, y, x['ego_status'], sensor_displacement)
        raw['depth'] = model.compute_depth_loss(y['gt_depth'],pred['depth']) / model.depth_net.loss_depth_weight
        assert raw.keys() == weights.keys()
        total = sum(raw[k]*weights[k] for k in weights)
    return pred, raw, total


def train(a):
    cfg = read(a.config)
    src = read(cfg['source_config'])
    params = read(a.schedule)
    weights = src['loss_weights']
    gate = read(a.direct/'summary.json')
    lock = read(a.direct/'identity.json')
    assert gate['complete']['n'] == 5119 and gate['complete']['avg_l2_m'] >= cfg['max_avg_l2_m']
    assert not gate['below_threshold'] and lock['config_sha256'] == digest(a.config)
    assert gate['checkpoint_sha256'] == lock['checkpoint_sha256']
    if not a.smoke:
        assert read(a.probe/'completed.json') == dict(step=2, ema_updates=2, smoke=True)
        proof_run = read(a.probe/'run.json')
        assert proof_run['training'] == params and proof_run['training_source'] == digest(__file__)
        assert proof_run['loss_source'] == digest('mmdet3d/models/fbbev/planner_head/nuscenes_v4_losses.py')
        assert proof_run['data'] == digest(a.inputs/'train.npz')
    assert lock['val_sha256'] == digest(a.inputs/'val.npz')
    device, proof = setup()
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    assert rank == device.index and dist.get_world_size() == 4
    if not rank:
        a.out.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    save(a.out/f'device{rank}.json',proof)
    dataset = Scenes(cfg, a.inputs, 'train', depth=True)
    indices = epoch_indices(len(dataset), 0, rank)
    loader = DataLoader(dataset, sampler=indices, batch_size=cfg['batch'], num_workers=cfg['workers'],
                        pin_memory=True, persistent_workers=True, prefetch_factor=2)
    assert len(loader) == 748
    model, identity = model_and_identity(a,cfg)
    assert identity == {k:v for k,v in lock.items() if k != 'val_sha256'}
    model.to(device)
    ddp = DistributedDataParallel(model,device_ids=[rank])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')]),
              dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad])]
    opt = torch.optim.AdamW(groups, weight_decay=src['weight_decay'])
    monitor = TrainingMonitor(a.out,device,rank,4)
    total_steps = len(loader)*params['epochs']
    if not rank:
        stream = (a.out/'iterations.jsonl').open('x',buffering=1)
        save(a.out/'run.json',dict(initial=identity, training=params, weights=weights, data=digest(a.inputs/'train.npz'),
                                   loss_source=digest('mmdet3d/models/fbbev/planner_head/nuscenes_v4_losses.py'),
                                   training_source=digest(__file__), base_train_source=digest('env/e2e/train_nuscenes.py'),
                                   direct_summary=digest(a.direct/'summary.json'), steps=total_steps))
    step = 0
    for epoch in range(1,params['epochs']+1):
        indices[:] = epoch_indices(len(dataset),epoch-1,rank)
        ddp.train()
        torch.manual_seed((epoch-1)*4+rank)
        start = time.monotonic()
        for batch in loader:
            x,y = move(batch,device)
            pred,raw,total = objective(ddp,model,x,y,weights)
            with torch.no_grad():
                stats = torch.stack([total,*[raw[k] for k in weights],
                                     trajectory_distance(pred['poses'][:,:6,:2]),trajectory_distance(y['target'][...,:2])])
                dist.all_reduce(stats)
                stats /= 4
                monitor.check_finite(stats,step+1,epoch)
            total.backward()
            if step < 2:
                assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),src['grad_clip'])
            monitor.check_finite(norm,step+1,epoch,phase='gradient')
            factor = rate(step,total_steps,params)
            rates = [params[k]*factor for k in ('lr','backbone_lr')]
            for group,lr in zip(opt.param_groups,rates):
                group['lr'] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            _update_ema(ema,model,params['ema_decay'],step)
            if step <= 100 or step % 100 == 0:
                verify_device_nodes()
            if not rank:
                values = dict(zip(['total',*weights],stats[:-2].tolist()))
                progress = (stats[-2]/stats[-1].clamp_min(1e-5)).item()
                monitor.training(step,values,norm.item(),progress,rates)
                row = dict(epoch=epoch,step=step,losses=values,grad=norm.item(),progress=progress,
                           peak_mib=torch.cuda.max_memory_allocated()/2**20, lr=rates[0],
                           timestamp=time.time(),seconds=time.monotonic()-start)
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                if step <= 2 or step % 20 == 0:
                    print(json.dumps(row),flush=True)
            del x,y,pred,raw,total,batch
            if a.smoke and step == 2:
                break
        dist.barrier()
        if a.smoke:
            break
        if epoch == params['epochs']:
            _recalibrate_ema_bn(ema,loader,device,4,num_batches=params['bn_batches'])
        if not rank:
            path = a.out/f'epoch_{epoch}.pth'
            ck = dict(model=model.state_dict(),ema=ema.state_dict(),config=cfg,step=step,epoch=epoch,
                      ema_updates=step,adapter_sha256=digest('env/e2e/nuscenes_v4.py'),
                      source_release=read(Path(src['work_dir'])/'gate_b/release.json'),
                      schedule=params,source=identity,optimizer=opt.state_dict())
            torch.save(ck,path.with_suffix('.partial'))
            path.with_suffix('.partial').replace(path)
            save(path.with_suffix('.json'),dict(sha256=digest(path),epoch=epoch,step=step))
        dist.barrier()
    monitor.close()
    verify_device_nodes()
    dist.barrier()
    if not rank:
        stream.close()
        assert step == (2 if a.smoke else total_steps)
        save(a.out/'completed.json',dict(step=step,ema_updates=step,smoke=a.smoke))
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = options()
    parser.add_argument('--schedule',type=Path,required=True)
    parser.add_argument('--direct',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--probe',type=Path)
    train(parser.parse_args())
