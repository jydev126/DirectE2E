"""Build the official BEVPoolv2 CUDA extension with the vendor PPU toolchain."""
from pathlib import Path
import shutil
import torch
from torch.utils.cpp_extension import load

root = Path(__file__).resolve().parent.parent
package = root / "mmdet3d/ops/bev_pool_v2"
assert torch.__version__ == "2.9.0+ali.10.ppu2.1.0.cu130"
extension = load(
    name="bev_pool_v2_ext",
    sources=[str(package / "src/bev_pool.cpp"), str(package / "src/bev_pool_cuda.cu")],
    extra_cflags=["-O2"],
    extra_cuda_cflags=["-O2"],
    with_cuda=True,
    verbose=True,
)
dst = package / Path(extension.__file__).name
shutil.copy2(extension.__file__, dst)
print("Built:", dst)
