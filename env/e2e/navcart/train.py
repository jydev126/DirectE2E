"""Same execution path for the 100-update gate and the independent 10-epoch fit."""
import copy
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

from .model import CONFIG, Dataset, build_model, load_config, torch, np
from .watch import AUTO, decisions, digest, dump, load, verify
from env.e2e.v4b_runtime import setup_5090, move
from env.e2e.v4b_train import epoch_indices, lr_factor, update_ema
from env.e2e.v4l_runtime import build_optimizer, training_forward_v4l
from env.e2e.v4l_val import validate_v4l
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter


def rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])


def finite(m):
    assert torch.isfinite(torch.stack(torch._foreach_norm(list(m.parameters())))).all()


def save_checkpoint(path, epoch, cfg, model, ema, opt, step, micro):
    states = [None]*8
    dist.all_gather_object(states,rng())
    if dist.get_rank()==0:
        tmp = path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                        epoch=epoch,global_step=step,config=cfg,rng=states,micro=micro),tmp)
        tmp.replace(path)
        dump(path.with_suffix('.json'),dict(epoch=epoch,step=step,sha256=digest(path)))
    dist.barrier()


def restore(path,cfg,model,ema,opt,micro):
    proof = load(path.with_suffix('.json'))
    if dist.get_rank()==0:
        assert digest(path)==proof['sha256']
    dist.barrier()
    ck = torch.load(path,map_location='cpu',weights_only=False)
    assert ck['config']==cfg and ck['micro']==micro and ck['global_step']==proof['step']
    assert ck['epoch']==proof['epoch'] and len(ck['rng'])==8
    model.load_state_dict(ck['model'],strict=True)
    ema.load_state_dict(ck['ema'],strict=True)
    opt.load_state_dict(ck['optimizer'])
    assert len(opt.state)>0
    restore_rng(ck['rng'][dist.get_rank()])
    finite(model)
    finite(ema)
    return proof


@torch.no_grad()
def probe(model,x):
    model.eval()

    def predict(images):
        batch = dict(x,images=images)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            bev = model.encode_bev(batch)
        pred = model.planner_head(bev.float(),x['ego_status'],x['command'])
        assert torch.equal(pred['score'].argmax(1),pred['selected'])
        return pred
    base = predict(x['images'])
    masked = x['images'].clone()
    masked[:,:,0] = 0
    results = []
    for img in (masked,torch.zeros_like(masked)):
        pred = predict(img)
        results.append(float((base['poses'][...,:2]-pred['poses'][...,:2]).norm(dim=-1).max()))
    return base['poses'],results


def main(gate,micro):
    cfg = load_config(CONFIG)
    assert cfg['global_batch_size']==32 and micro in (2,4) and cfg['epochs']==10
    rank = int(os.environ['RANK'])
    device,proof = setup_5090(True,True,cfg['seed']+rank)
    assert proof['name'].endswith('RTX 5090') and proof['world_size']==8
    dist.init_process_group('nccl',timeout=timedelta(minutes=60))
    work = Path(cfg['work_dir'])
    out = work/('gate_100' if gate else 'train')
    out.mkdir(parents=True,exist_ok=True)
    if not gate:
        passed = load(work/'gate_100/summary.json')
        assert passed['passed'] and passed['config']==digest(CONFIG) and passed['micro']==micro
    ds = Dataset(cfg,'train')
    val = Dataset(cfg,'val')
    assert len(ds)==85109 and len(val)==18179
    model = build_model(cfg,True).to(device)
    ddp = DistributedDataParallel(model,device_ids=[rank],static_graph=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = build_optimizer(model,cfg)
    acc = 4//micro
    curve = []
    if not gate and (out/'curve.json').exists():
        curve = load(out/'curve.json')
        decisions(curve,cfg['val_epochs'])
    if curve:
        r = restore(out/f'epoch_{len(curve)}.pth',cfg,model,ema,opt,micro)
        assert r['sha256']==curve[-1]['checkpoint_sha256']
    if rank==0:
        dump(out/'config.json',cfg)
        writer = SummaryWriter(str(out/'tb'),purge_step=len(curve)*2660+1)
    per = 2660
    records = []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(curve)+1,11):
        if curve and decisions(curve,cfg['val_epochs'])['trigger']:
            break
        steps = 100 if gate else per
        path = out/f'epoch_{epoch}.pth'
        if not gate and path.with_suffix('.json').exists():
            saved = restore(path,cfg,model,ema,opt,micro)
            assert saved['step']==per*epoch
        else:
            ids = epoch_indices(len(ds),epoch,rank,8,4)[:steps*4]
            loader = DataLoader(Subset(ds,ids),batch_size=micro,shuffle=False,num_workers=cfg['workers'],
                                prefetch_factor=cfg['prefetch_factor'],pin_memory=True,drop_last=True)
            assert len(loader)==steps*acc
            ddp.train()
            started = time.monotonic()
            it = iter(loader)
            for j in range(steps):
                g = (epoch-1)*per+j+1
                scale = lr_factor(g-1,per*10,cfg)
                for group,key in zip(opt.param_groups,['backbone_lr','lr'],strict=True):
                    group['lr'] = cfg[key]*scale
                opt.zero_grad(set_to_none=True)
                values = 0
                for _ in range(acc):
                    x,y = move(next(it),device)
                    loss,parts,pred = training_forward_v4l(ddp,x,y,cfg['loss_weights'],True)
                    assert torch.isfinite(loss) and torch.equal(pred['selected'],pred['score'].argmax(-1))
                    values = values+torch.stack([loss.detach(),*(v.detach() for v in parts.values())])/acc
                    (loss/acc).backward()
                    del pred,loss,parts
                if gate:
                    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
                opt.step()
                update_ema(ema,model,cfg['ema_decay'])
                dist.all_reduce(values,op=dist.ReduceOp.AVG)
                assert torch.isfinite(values).all() and values[-1]>0
                if gate or j%100==0:
                    finite(model)
                    finite(ema)
                dt = time.monotonic()-started
                started = time.monotonic()
                rec = dict(step=g,total=float(values[0]),depth=float(values[-1]),grad=float(norm),dt=dt,
                           lr=opt.param_groups[-1]['lr'])
                records.append(rec)
                if rank==0:
                    for k,v in rec.items():
                        writer.add_scalar('train/'+k,v,g)
                    if j==0 or (j+1)%25==0:
                        print(epoch,j+1,rec)
                        writer.flush()
            del it, loader
            finite(model)
            finite(ema)
            if gate:
                # DDP syncs buffers before forward. The last training batch then
                # updates BN locally, while the checkpoint stores rank 0 buffers.
                # Compare identical states on every rank for the restore test.
                for buf in model.buffers():
                    dist.broadcast(buf, 0)
                pre,disp = probe(model,x)
                assert any(not torch.equal(a,b) for a,b in zip(ema.parameters(),model.parameters()))
            save_checkpoint(path,epoch,cfg,model,ema,opt,g,micro)
        if gate:
            restore(path,cfg,model,ema,opt,micro)
            after,_ = probe(model,x)
            torch.testing.assert_close(pre,after,atol=0,rtol=0)
            local = dict(proof,peak=torch.cuda.max_memory_allocated()/2**30,blackout=disp)
            ranks = [None]*8
            dist.all_gather_object(ranks,local)
            if rank==0:
                dump(out/'iterations.json',records)
                assert len({r['uuid'] for r in ranks})==8 and max(r['peak'] for r in ranks)<30
                assert max(r['blackout'][0] for r in ranks)>=1 and max(r['blackout'][1] for r in ranks)>=5
                for key in ('total','depth'):
                    assert np.mean([r[key] for r in records[:20]])>np.mean([r[key] for r in records[-20:]]),key
                dump(out/'summary.json',dict(passed=True,updates=steps,ranks=ranks,config=digest(CONFIG),micro=micro,
                                             median_s=float(np.median([r['dt'] for r in records[10:]]))))
            break
        for buf in ema.buffers():
            dist.broadcast(buf,0)
        saved = load(path.with_suffix('.json'))
        state = rng()
        metrics = validate_v4l(ema,val,device,cfg['eval_dir'],f'epoch_{epoch}',saved['sha256'],True,micro,cfg['workers'])
        restore_rng(state)
        assert metrics['slices']['all']['n']==18179 and metrics['checkpoint_sha256']==saved['sha256']
        curve.append(dict(epoch=epoch,step=epoch*per,pdms=metrics['val_score'],checkpoint_sha256=saved['sha256']))
        decision = decisions(curve,cfg['val_epochs'])
        if rank==0:
            writer.add_scalar('val/PDMS',metrics['val_score'],epoch*per)
            writer.flush()
            link = out/'pending.link'
            link.unlink(missing_ok=True)
            link.symlink_to(f"epoch_{decision['best']['epoch']}.pth")
            link.replace(out/'best.pth')
            dump(out/'best.json',decision['best'])
            dump(out/'curve.json',curve)
            print('validated',decision)
        dist.barrier()
        if (AUTO/'STOP').exists():
            break
    if rank==0:
        writer.close()
        if not gate:
            decision = verify(cfg,{})
            if decision['trigger'] or len(curve)==10:
                dump(AUTO/'navcart.json',dict(decision,reason='two_declines' if decision['trigger'] else 'max_epochs'))
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    main(sys.argv[1]=='gate',int(sys.argv[2]))
