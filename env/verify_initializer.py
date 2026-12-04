"""Verify the official nuImages initializer matches the complete image backbone."""
import argparse
from runtime import load_config, resolve
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=resolve,required=True)
parser.add_argument('--checkpoint',type=resolve,required=True)
args=parser.parse_args()
from pathlib import Path
import os
import torch
from mmcv import Config
from mmdet3d.models import build_model

root = Path(__file__).resolve().parents[1]
repo = root
os.chdir(repo)
cfg = load_config(args.config)
assert any(h.type == "TensorboardLoggerHook" for h in cfg.log_config.hooks)
print("Training config validated:", cfg.runner, cfg.optimizer.lr, flush=True)
path = args.checkpoint
cfg.model.img_backbone.init_cfg.checkpoint = str(path)
model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
ckpt = torch.load(path, map_location="cpu", weights_only=True)
raw = ckpt.get("state_dict", ckpt)
prefix = cfg.model.img_backbone.init_cfg.prefix
state = {k[len(prefix):]: v for k,v in raw.items() if k.startswith(prefix)}
target = model.img_backbone.state_dict()
missing = [k for k in target if k not in state]
unexpected = [k for k in state if k not in target]
mismatch = [k for k in target if k in state and target[k].shape != state[k].shape]
print("Initializer", path, path.stat().st_size, "bytes", flush=True)
print("Backbone entries", len(target), "matches", len(target) - len(missing) - len(mismatch),
      "missing", missing, "unexpected", unexpected, "mismatch", mismatch, flush=True)
assert not (missing or unexpected or mismatch)
model.img_backbone.load_state_dict(state, strict=True)
model.init_weights()
for k,v in model.img_backbone.state_dict().items():
    torch.testing.assert_close(v, state[k], rtol=0, atol=0)
print("Official init_weights uses exact backbone checkpoint; verification passed", flush=True)
