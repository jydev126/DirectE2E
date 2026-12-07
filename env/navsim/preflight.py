"""Real NAVSIM TF32/FP32 forward comparison and resolved-config drift rejection."""
import argparse
import copy
import json
from pathlib import Path

import torch

from env.navsim.data import NavtrainDataset
from env.navsim.train import move
from env.navsim.visual_config import visual_identity, validate_visual_checkpoint
from mmdet3d.models.navsim_planner import NavsimPlanner
import os


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--visual-ema', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    torch.manual_seed(cfg['seed'])
    model = NavsimPlanner(cfg['visual_config'])
    model.load_visual_ema(args.visual_ema)
    model.cuda().eval().requires_grad_(False)
    resolved, digest = visual_identity(cfg['visual_config'])
    checkpoint = dict(config=cfg, resolved_visual_config=resolved, visual_config_sha256=digest)
    validate_visual_checkpoint(checkpoint)
    rejected = []
    for field in ('mean', 'std', 'input_size', 'grid_config'):
        altered = copy.deepcopy(checkpoint)
        altered['resolved_visual_config'][field] = 'drift'
        try:
            validate_visual_checkpoint(altered)
        except ValueError:
            rejected.append(field)
        else:
            raise AssertionError(f'Failed to reject {field} drift')
    rows = []
    for split in ('train', 'val'):
        dataset = NavtrainDataset(args.index, os.environ['OPENSCENE_DATA_ROOT'], split)
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [0, 1]), batch_size=2)
        x, _ = move(next(iter(loader)), torch.device('cuda'))
        with torch.no_grad():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            reference = model(x).cpu()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = cfg.get('tf32_cudnn', True)
            outputs = [model(x).cpu() for _ in range(3)]
        for iteration, output in enumerate(outputs):
            delta = output-reference
            rows.append(dict(split=split, repeat=iteration, finite=bool(torch.isfinite(output).all()),
                             max_abs=float(delta.abs().max()), xy_max_abs_m=float(delta[..., :2].abs().max()),
                             heading_max_abs_rad=float(delta[..., 2].abs().max()),
                             relative_l2=float(delta.norm()/reference.norm().clamp_min(1e-12)),
                             repeat_max_abs=float((output-outputs[0]).abs().max())))
    passed = all(r['finite'] and r['max_abs'] < .01 and r['relative_l2'] < .01 for r in rows)
    report = dict(tf32_safe=passed, threshold=dict(max_abs=.01, relative_l2=.01),
                  scope='two train plus two val samples; batch=2; three repeated eval forwards; full training stability checked separately',
                  fp32=dict(matmul=False, cudnn=False), candidate=dict(matmul=True, cudnn=cfg.get('tf32_cudnn', True)),
                  visual_config_sha256=digest, rejected_drift_fields=rejected, comparisons=rows)
    (args.out/'precision.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
