"""Project-only CUDA 12.8 compiler for gsplat. No device access."""

import json
import os
import subprocess
from pathlib import Path

from .assets import OSS, download, sha

base = "https://developer.download.nvidia.com/compute/cuda/redist/"
root = Path(os.environ["ALPASIM_RUNTIME"])
dest = root / "cuda"
assert not os.environ["CUDA_VISIBLE_DEVICES"] and Path(os.environ["CUDA_HOME"]) == dest
manifest = root / "tmp/redistrib_12.8.1.json"
if not manifest.exists():
    subprocess.run(["curl", "-fsSL", base + manifest.name, "-o", manifest], check=True)
assert sha(manifest) == "249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17"
src = json.loads(manifest.read_text())
dest.mkdir(exist_ok=True)
for key in ["cuda_cccl", "cuda_cudart", "cuda_nvcc"]:
    row = src[key]["linux-x86_64"]
    path = row["relative_path"]
    archive = download(
        base + path, OSS / "toolkit" / Path(path).name, int(row["size"]), row["sha256"], chunk=8 << 20
    )
    subprocess.run(
        ["tar", "-xJf", archive, "--strip-components=1", "--no-same-owner", "-C", dest], check=True
    )
if not (dest / "lib64").exists():
    (dest / "lib64").symlink_to("lib")
subprocess.run(["nvcc", "--version"], check=True)
cu = root / "tmp/sm120.cu"
cu.write_text("__global__ void noop() {}\n")
subprocess.run(["nvcc", "-arch=sm_120", "-c", cu, "-o", cu.with_suffix(".o")], check=True)
print("sm_120 compile OK")
