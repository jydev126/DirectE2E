"""Evaluate pre-terminal EMA weights with the same train-only BN subset as epoch 3."""
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from env.e2e.continue_nuscenes_v4 import (
    validate, setup, read, save, digest, options, model_and_identity, Scenes,
    epoch_indices, _recalibrate_ema_bn, Path)


def run(a):
    cfg = read(a.config)
    device,proof = setup()
    dist.init_process_group('nccl')
    rank = device.index
    assert rank == dist.get_rank() and dist.get_world_size()==4
    folder = a.checkpoint.parent
    assert read(folder/'run.json')['data'] == digest(a.inputs/'train.npz')
    train = Scenes(cfg,a.inputs,'train',depth=True)
    val = Scenes(cfg,a.inputs,'val')
    opts = dict(batch_size=8,num_workers=cfg['workers'],pin_memory=True,persistent_workers=True)
    loader = DataLoader(train,sampler=epoch_indices(len(train),2,rank),**opts)
    val_loader = DataLoader(val,sampler=range(rank,len(val),4),**opts)
    model,identity = model_and_identity(a,cfg)
    model.to(device).eval().requires_grad_(False)
    ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    assert ck['epoch'] < 3 and ck['step']==ck['epoch']*748
    _recalibrate_ema_bn(model,loader,device,4,num_batches=32)
    for name,p in model.named_parameters():
        assert torch.equal(p.cpu(),ck['ema'][name])
    path = a.out/a.checkpoint.name
    if not rank:
        a.out.mkdir(parents=True,exist_ok=True)
        assert not path.exists()
        ck['bn_calibration'] = dict(source=identity,seed=2,batches=32,script=digest(__file__))
        ck['ema'] = model.state_dict()
        torch.save(ck,path.with_suffix('.partial'))
        path.with_suffix('.partial').replace(path)
        save(path.with_suffix('.json'),dict(step=ck['step'],epoch=ck['epoch'],sha256=digest(path)))
    dist.barrier()
    identity.update(checkpoint=str(path),checkpoint_sha256=read(path.with_suffix('.json'))['sha256'],
                    val_sha256=digest(a.inputs/'val.npz'))
    validate(a.evaluation,val_loader,model,device,proof,identity,a.inputs)
    dist.destroy_process_group()


if __name__=='__main__':
    p=options()
    p.add_argument('--evaluation',type=Path,required=True)
    run(p.parse_args())
