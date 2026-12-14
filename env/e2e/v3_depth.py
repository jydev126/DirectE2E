"""Single post-selection depth pass on the historical 1,069 val frames."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from env.e2e.v3_data import read, save, sha, V3Dataset
from env.e2e.v3_runtime import build, setup, move
from env.navsim.visual_config import validate_visual_checkpoint
from env.navsim.device_guard import verify_device_nodes


@torch.no_grad()
def main(a):
    device, proof = setup()
    cfg = read(a.config)
    summary = read(a.eval/'official_summary.json')
    ckpt = a.work / f"train/epoch_{summary['best_epoch']}.pth"
    assert sha(ckpt) == summary['best']['checkpoint_sha256']
    data = torch.load(ckpt, map_location='cpu', weights_only=False)
    validate_visual_checkpoint(data)
    assert cfg == data['config'] and data['epoch'] == summary['best_epoch']
    model = build(cfg, a.nuimages)
    model.load_state_dict(data['ema'], strict=True)
    model.to(device).eval()
    val = V3Dataset(cfg, 'val')
    val.measure_depth = True
    loader = DataLoader(val, sampler=sorted(val.depth_subset), batch_size=8, num_workers=6)
    bins = torch.arange(118, device=device).float()*.5+1.25
    absolute, blocks, seen = 0., 0, []
    for batch in loader:
        x, y = move(batch, device)
        _, prob = model.encode_sweep(x['images'][:,3], x['intrinsics'][:,3], x['camera_to_ego'][:,3],
                                     return_depth=True)
        mean = (prob*bins[None,None,:,None,None]).sum(2)
        keep = y['gt_depth'] > 0
        absolute += (mean[keep].double()-y['gt_depth'][keep].double()).abs().sum().item()
        blocks += int(keep.sum())
        seen.extend(y['index'].tolist())
    assert seen == sorted(val.depth_subset) and blocks == 5555807
    verify_device_nodes()
    save(a.eval/'depth.json', dict(epoch=data['epoch'], frames=len(seen), blocks=blocks,
         mae_m=absolute/blocks, baseline_m=2.0421, device=proof))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('config','work','eval','nuimages'):
        p.add_argument('--'+arg, required=True, type=Path)
    main(p.parse_args())
