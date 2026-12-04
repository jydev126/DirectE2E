"""Non-training PPU runtime and relevant dependency checks."""
import importlib
import sys
import argparse
from runtime import load_config, resolve
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=resolve,required=True)
args=parser.parse_args()
from pathlib import Path

import torch

root = Path(__file__).resolve().parent.parent
assert Path(sys.prefix).resolve() == (root / ".venv").resolve(), sys.prefix
assert torch.__version__ == "2.9.0+ali.10.ppu2.1.0.cu130", torch.__version__
assert Path(torch.__file__).resolve().is_relative_to("/opt/ac2")
assert torch.cuda.device_count() > 0
print("Python", sys.version, flush=True)
print("Torch", torch.__version__, torch.__file__, flush=True)
print("PPUs", torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), flush=True)
x = torch.arange(4, dtype=torch.float32, device="cuda", requires_grad=True)
x.square().sum().backward()
torch.cuda.synchronize()
torch.testing.assert_close(x.grad.cpu(), torch.tensor([0., 2., 4., 6.]))
print("Minimal PPU forward/backward passed.", flush=True)
required = ["numpy", "torchvision", "mmcv", "mmcv.ops", "mmdet", "mmseg",
            "mmdet3d", "nuscenes", "shapely", "numba", "yapf", "tensorboard"]
for name in required:
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", ""), getattr(mod, "__file__", ""), flush=True)
from mmcv import Config
cfg = load_config(args.config)
assert cfg.model.type == "BEVPlanner"
print("Official BEV-Planner config loads.", flush=True)
