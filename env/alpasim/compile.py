"""Warm only the gsplat build cache, without allocating a device."""
import os

import torch

if os.environ["CUDA_VISIBLE_DEVICES"] or os.environ["TORCH_CUDA_ARCH_LIST"] != "12.0":
    raise ValueError("Build on CPU for sm_120")
from gsplat.cuda._backend import _C  # noqa: E402

assert _C and not torch.cuda.is_initialized()
print("gsplat CPU build", _C.__file__, "cuda_initialized", torch.cuda.is_initialized())
