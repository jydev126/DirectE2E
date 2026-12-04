"""Baseline operator and model-construction checks (no training)."""
import argparse
from runtime import load_config, resolve
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=resolve,required=True)
args=parser.parse_args()
from pathlib import Path

from mmcv import Config
from mmdet3d.ops.bev_pool_v2.bev_pool import test_bev_pool_v2

root = Path(__file__).resolve().parent.parent
test_bev_pool_v2()
print("Official BEVPoolv2 PPU forward and gradient test passed.", flush=True)

from mmdet3d.models import build_model

cfg = load_config(args.config)
model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
assert type(model).__name__ == "BEVPlanner"
print("Baseline model construction:", type(model).__name__, sum(p.numel() for p in model.parameters()), flush=True)
