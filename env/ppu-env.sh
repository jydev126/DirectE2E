#!/usr/bin/env bash
# Source from the remote DirectE2E project; do not source UniAD's env.
# Shared vendor SDK and precompiled OpenMMLab sources are read-only inputs.
_directe2e_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DIRECTE2E_ROOT="$_directe2e_root"
export PPU_SDK=/ada/yjy/ppu-sdk
export CUDA_HOME="$PPU_SDK/CUDA_SDK"
export PATH="$DIRECTE2E_ROOT/.venv/bin:/ada/yjy/bin:$CUDA_HOME/bin:/opt/ac2/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib:/opt/accl-p:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib:${LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.0
export TMPDIR="$DIRECTE2E_ROOT/tmp"
export XDG_CACHE_HOME="$DIRECTE2E_ROOT/.cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_NO_MANAGED_PYTHON=1
export UV_PYTHON_DOWNLOADS=never
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TRITON_HOME="$XDG_CACHE_HOME/triton"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton-autotune"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
# BEV-Planner has its own mmdet3d. Never put UniAD's mmdet3d on this path.
export PYTHONPATH="$DIRECTE2E_ROOT:/ada/yjy/compat-shapely:/ada/yjy/sources/mmcv-1.6.1:/ada/yjy/sources/mmdetection-v2.26.0:/ada/yjy/sources/mmsegmentation-v0.29.1:/ada/yjy/sources/mmclassification-0.25.0"
# Existing user-workspace libc write guard (as used by UniAD).
export LD_PRELOAD=/ada/yjy/uniad_ppu_write_guard.so
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
unset _directe2e_root
