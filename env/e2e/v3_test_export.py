"""One guarded V3-A export. Scoring never invokes the model."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
import yaml

from env.e2e.v3_data import V3Dataset, read, save, sha
from env.e2e.v3_runtime import setup, build
from env.navsim.data import features, sensor_config
from env.navsim.device_guard import verify_device_nodes
from env.navsim.visual_config import validate_visual_checkpoint

WEIGHT = '8ae335622c53f97b34da3184aa414b34d095dc98666a7bbb5f2ed992ee2ff10d'
DEFAULT = dict(alpha_col=1.5, alpha_hw=.5, w_jerk=.02, w_prog=0., w_im=.1)
ADAPTED = dict(DEFAULT, w_prog=.15, w_im=.05)


class Inputs(Dataset):
    def __init__(self, scenes, tokens):
        self.scenes, self.tokens = scenes, tokens

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        import cv2
        cv2.setNumThreads(1)
        return i, features(self.scenes.get_agent_input_from_token(str(self.tokens[i])))


def forward(model, batch, device):
    pred = model({k: v.to(device, non_blocking=True) for k, v in batch.items()}, return_details=True)
    out = {k: pred[k].cpu().numpy() for k in ('z_safe','z_im','fixed','log_im','progress','score','selected')}
    out['poses64'] = pred['layers'][-1]['poses'].cpu().numpy()
    out['ego_status'] = batch['ego_status'].numpy()
    for key, weights in [('default', DEFAULT), ('adapted', ADAPTED)]:
        score = out['fixed'] + weights['w_im'] * out['log_im'] + weights['w_prog'] * out['progress']
        if key == 'default':
            np.testing.assert_array_equal(out['selected'], score.argmax(1))
        else:
            out['adapted_score'] = score
            out['adapted'] = score.argmax(1)
    if not all(np.isfinite(x).all() for x in out.values()):
        raise FloatingPointError('Nonfinite forward')
    return out


@torch.no_grad()
def main(a):
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import SceneLoader
    device, proof = setup()
    rank = device.index
    assert int(os.environ['WORLD_SIZE']) == 4 and int(os.environ['RANK']) == rank
    dist.init_process_group('nccl')
    cfg = read(a.config)
    summary = read(a.val / 'val_summary.json')
    release = summary['release']
    assert cfg['energy'] == DEFAULT and summary['best_epoch'] == 8
    assert all((f['w_prog'], f['w_im']) == (.15,.05) for f in summary['folds'])
    assert sha(a.checkpoint) == WEIGHT == summary['best']['checkpoint_sha256']
    assert sha(a.nuimages) == release['nuimages_sha256'] and sha(a.config) == release['config_sha256']
    assert sha(Path(cfg['cache'])/'navtrain_anchors_64_disp.npy') == release['anchor_sha256']
    for name, h in release['source_sha256'].items():
        assert sha(name) == h, name
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    validate_visual_checkpoint(ck)
    assert ck['config'] == cfg and ck['epoch'] == 8 and ck['ema_updates'] == ck['step'] == 21280
    assert ck['identity'] == release
    model = build(cfg, a.nuimages)
    model.load_state_dict(ck['ema'], strict=True)
    del ck
    model.to(device).eval()
    val = V3Dataset(cfg, 'val')
    probe = np.arange(rank,32,4)
    x, _ = next(iter(DataLoader(val, batch_size=8, sampler=probe)))
    out = forward(model,x,device)
    with np.load(a.val/'epoch_8/candidates.npz') as ref:
        np.testing.assert_array_equal(out['selected'], ref['selected'][probe])
        err = float(np.abs(out['poses64'] - ref['poses'][probe]).max())
        assert err < 1e-4, err
    proof.update(val_max_abs=err, deterministic=torch.are_deterministic_algorithms_enabled(),
                 tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32])
    assert proof['deterministic'] and all(proof['tf32'])
    print('preflight', rank, proof, flush=True)
    save(a.out/f'device_{rank}.json',proof)
    dist.barrier()
    if rank == 0:
        with (a.out/'frozen.json').open('x') as f:
            json.dump(dict(epoch=8,key='ema',checkpoint=str(a.checkpoint),sha256=WEIGHT,
                 default=DEFAULT,adapted=ADAPTED,config_sha256=sha(a.config),release=release['snapshot'],
                 source_sha256=sha(__file__),started=time.time(),metadata_sha256=sha(a.meta)),f,indent=2)
    dist.barrier()
    with np.load(a.meta) as meta:
        tokens, logs = meta['tokens'], meta['log_names']
    split = Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml'
    spec = yaml.safe_load(split.read_text())
    assert len(tokens)==len(set(tokens))==12146 and len(set(logs))==136 and set(tokens)==set(spec['tokens'])
    for k in ('_target_','_convert_'):
        spec.pop(k,None)
    root = Path(os.environ['OPENSCENE_DATA_ROOT'])
    scenes = SceneLoader(root/'navsim_logs/test',root/'sensor_blobs/test',SceneFilter(**spec),sensor_config())
    assert set(scenes.tokens)==set(tokens)
    np.testing.assert_array_equal(logs,[scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
    for split in ('train','val'):
        rr = read(Path(cfg['manifests'])/(split+'_manifest.json'))['records']
        assert set(tokens).isdisjoint(r['token'] for r in rr) and set(logs).isdisjoint(r['log'] for r in rr)
    loader = DataLoader(Inputs(scenes,tokens), batch_size=8, sampler=range(rank,len(tokens),4),
                        num_workers=6,prefetch_factor=2,pin_memory=True)
    start = time.time()
    for block, (ids,batch) in enumerate(loader):
        data = forward(model,batch,device)
        ids = ids.numpy()
        data.update(index=ids,tokens=tokens[ids],log_names=logs[ids])
        if block%40==0:
            print('export',rank,block,len(loader),time.time()-start,flush=True)
        if block%20==0:
            parts = []
        parts.append(data)
        if block%20==19 or block==len(loader)-1:
            file = a.out/f'rank_{rank}_{block//20:03d}.npz'
            with file.with_suffix('.part').open('xb') as stream:
                np.savez(stream,**{k:np.concatenate([r[k] for r in parts]) for k in data})
            file.with_suffix('.part').rename(file)
    save(a.out/f'done_{rank}.json',dict(nodes=verify_device_nodes(),frames=len(loader.sampler),seconds=time.time()-start))
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('config','nuimages','val','checkpoint','meta','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    main(parser.parse_args())
