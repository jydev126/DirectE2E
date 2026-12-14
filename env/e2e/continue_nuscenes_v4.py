"""Continue nuScenes V4 from the matched raw/EMA/AdamW states and select by full val."""
import copy
import json
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from env.e2e.train_nuscenes_v4 import (
    Scenes, epoch_indices, verify_device_nodes, move, objective, setup, model_and_identity,
    options, digest, read, save, TrainingMonitor, _update_ema, _recalibrate_ema_bn, Path)
from env.e2e.nuscenes_v4 import infer
from env.e2e.nuscenes_v4_summary import summarize


def validate(root, loader, model, device, proof, identity, inputs):
    rank = device.index
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
        save(root/'identity.json', identity)
    dist.barrier()
    start = time.monotonic()
    parts = [infer(model, batch, device) for batch in loader]
    d = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for key in ('scene','token'):
        d[key] = loader.dataset.meta[key][d['index']]
    path = root/f'rank{rank}.npz'
    with path.open('xb') as f:
        np.savez(f, **d)
    save(path.with_suffix('.json'),dict(**identity,proof=proof,seconds=time.monotonic()-start,
         samples=len(d['index']),end_nodes=verify_device_nodes(),sha256=digest(path)))
    dist.barrier()
    if rank == 0:
        summarize(root,inputs)
    dist.barrier()
    return read(root/'summary.json')['complete']


def run(a):
    cfg = read(a.config)
    src = read(cfg['source_config'])
    weights = src['loss_weights']
    previous = read(a.checkpoint.parent/'run.json')
    assert previous['data'] == digest(a.inputs/'train.npz')
    assert previous['training_source'] == digest('env/e2e/train_nuscenes_v4.py')
    assert previous['loss_source'] == digest('mmdet3d/models/fbbev/planner_head/nuscenes_v4_losses.py')
    device,proof = setup()
    dist.init_process_group('nccl')
    rank = device.index
    assert rank == dist.get_rank() and dist.get_world_size()==4
    model,identity = model_and_identity(a,cfg)
    identity['val_sha256'] = digest(a.inputs/'val.npz')
    assert identity == read(a.baseline/'identity.json')
    base = read(a.baseline/'native_summary.json')
    assert base['checkpoint_sha256'] == identity['checkpoint_sha256']
    ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    step = first = ck['step']
    assert first == ck['ema_updates'] == ck['epoch']*748
    assert ck['source'] == previous['initial'] and ck['schedule']==previous['training']
    best = dict(**base['complete'],epoch=ck['epoch'],path=str(a.checkpoint),sha256=identity['checkpoint_sha256'])
    ema = copy.deepcopy(model).to(device).eval().requires_grad_(False)
    model.load_state_dict(ck['model'],strict=True)
    model.to(device)
    ddp = DistributedDataParallel(model,device_ids=[rank])
    groups = [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')]),
              dict(params=[p for p in model.img_backbone.parameters() if p.requires_grad])]
    opt = torch.optim.AdamW(groups,weight_decay=src['weight_decay'])
    opt.load_state_dict(ck['optimizer'])
    assert {int(v['step']) for v in opt.state.values()} == {first}
    init_lr = [g['lr'] for g in opt.param_groups]
    params = ck['schedule']
    del ck
    if not rank:
        a.out.mkdir(parents=True,exist_ok=False)
        save(a.out/'run.json',dict(initial=identity,previous=previous,source=digest(__file__),
             lr=a.lr,initial_lr=init_lr,patience=a.patience,limit=a.limit,warmup=100))
        stream = (a.out/'iterations.jsonl').open('x', buffering=1)
    dist.barrier()
    save(a.out/f'device{rank}.json',proof)
    monitor = TrainingMonitor(a.out,device,rank,4)
    train = Scenes(cfg,a.inputs,'train',depth=True)
    val = Scenes(cfg,a.inputs,'val')
    indices = epoch_indices(len(train),first//748-1,rank)
    opts = dict(batch_size=8,num_workers=cfg['workers'],pin_memory=True,persistent_workers=True)
    loader = DataLoader(train,sampler=indices,**opts)
    val_loader = DataLoader(val,sampler=range(rank,len(val),4),**opts)
    assert len(loader)==748
    probe = infer(ema,next(iter(val_loader)),device)
    with np.load(a.baseline/f'rank{rank}.npz') as ref:
        np.testing.assert_array_equal(probe['selected'],ref['selected'][:8])
        err = float(np.max(abs(probe['poses64']-ref['poses64'][:8])))
        assert err<1e-4
    save(a.out/f'probe{rank}.json',dict(max_error=err,step=step,free=torch.cuda.mem_get_info()[0]))
    dist.barrier()
    history = []
    for ep in range(first//748+1,a.limit+1):
        indices[:] = epoch_indices(len(train),ep-1,rank)
        ddp.train()
        torch.manual_seed((ep-1)*4+rank)
        start = time.monotonic()
        totals = []
        for batch in loader:
            x,y = move(batch,device)
            pred,raw,total = objective(ddp,model,x,y,weights)
            with torch.no_grad():
                stats = torch.stack([total]+[raw[k] for k in weights])
                dist.all_reduce(stats)
                stats /= 4
                monitor.check_finite(stats,step+1,ep)
            total.backward()
            if step-first<2:
                assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),src['grad_clip'])
            monitor.check_finite(norm,step+1,ep,phase='gradient')
            step += 1
            fraction = min((step-first)/100,1.)
            for group,old,peak in zip(opt.param_groups,init_lr,(a.lr,a.lr*.2)):
                group['lr'] = old+(peak-old)*fraction
            opt.step()
            opt.zero_grad(set_to_none=True)
            _update_ema(ema,model,params['ema_decay'],step)
            if step-first<=2 or step%100==0:
                verify_device_nodes()
            values = dict(zip(['total',*weights],stats.tolist()))
            totals.append(values['total'])
            if not rank:
                row = dict(step=step,epoch=ep,losses=values,grad=norm.item(),lr=opt.param_groups[0]['lr'],
                           timestamp=time.time(),seconds=time.monotonic()-start)
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                if step%20==0 or step-first<=2:
                    print(row,flush=True)
                    for k,v in values.items():
                        monitor.writer.add_scalar('train/'+k,v,step)
            del pred,raw,total,x,y,batch
            if step-first==2:
                dist.barrier()
                if not rank:
                    save(a.out/'resume_check.json',dict(step=step,passed=True))
        assert step == ep*748
        # Freeze calibration subset to the exact ordering used at the original endpoint.
        indices[:] = epoch_indices(len(train),first//748-1,rank)
        _recalibrate_ema_bn(ema,loader,device,4,num_batches=params['bn_batches'])
        path = a.out/f'epoch_{ep}.pth'
        if not rank:
            torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                config=cfg,step=step,ema_updates=step,epoch=ep,source=identity,schedule=params,
                continuation=read(a.out/'run.json'),adapter_sha256=digest('env/e2e/nuscenes_v4.py'),
                source_release=read(Path(src['work_dir'])/'gate_b/release.json')),path.with_suffix('.partial'))
            path.with_suffix('.partial').replace(path)
            save(path.with_suffix('.json'),dict(step=step,epoch=ep,sha256=digest(path)))
        dist.barrier()
        sha = read(path.with_suffix('.json'))['sha256']
        current = dict(identity,checkpoint=str(path),epoch=ep,step=step,checkpoint_sha256=sha)
        scores = validate(a.evaluation/f'epoch_{ep}',val_loader,ema,device,proof,current,a.inputs)
        item = dict(**scores,epoch=ep,train_loss=float(np.mean(totals)),path=str(path),sha256=sha)
        history.append(item)
        if scores['avg_l2_m'] < best['avg_l2_m']:
            best = item
        stale = ep-best['epoch']
        if not rank:
            monitor.writer.add_scalar('val/avg_l2_m',scores['avg_l2_m'],step)
            monitor.writer.flush()
            save(a.out/'selection.json',dict(best=best,history=history,stale=stale))
        if stale>=a.patience:
            break
    verify_device_nodes()
    dist.barrier()
    monitor.close()
    if not rank:
        stream.close()
        save(a.out/'completed.json',dict(step=step,best=best,reason='patience' if stale>=a.patience else 'limit'))
    dist.destroy_process_group()


if __name__=='__main__':
    p = options()
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--lr',type=float,required=True)
    p.add_argument('--patience',type=int,required=True)
    p.add_argument('--limit',type=int,required=True)
    run(p.parse_args())
