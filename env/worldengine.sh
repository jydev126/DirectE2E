#!/usr/bin/env bash
# Run a single command in the independent 5090 SimEngine environment.
set -euo pipefail
umask 002
cd "$(dirname "$0")/.."
root=$PWD/work_dirs/worldengine_runtime
export WORLDENGINE_ROOT=$root/src SIMENGINE_ROOT=$root/src/projects/SimEngine
export VIRTUAL_ENV=$root/venv CUDA_HOME=$root/cuda
export NAVSIM_DEVKIT_ROOT=$PWD/work_dirs/navsim_runtime/navsim
export NUPLAN_MAPS_ROOT=/dataset/yjy/navsim/maps
export PYTHONPATH="$SIMENGINE_ROOT:$WORLDENGINE_ROOT:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:/usr/bin:/bin"
read -r driver < /sys/module/nvidia/version
shim=/ada/yjy/.cache-5090/cuda-driver-host/$driver
for lib in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
    test -r "$shim/$lib" || { echo "Missing 5090 driver shim $lib" >&2; exit 1; }
done
unset LD_PRELOAD PYTHONHOME PPU_SDK
export LD_LIBRARY_PATH="$shim:$CUDA_HOME/lib64"
export XDG_CACHE_HOME=$root/cache TMPDIR=$root/tmp
export UV_CACHE_DIR=$root/cache/uv PIP_CACHE_DIR=$root/cache/pip
export TORCH_HOME=$root/cache/torch TORCH_EXTENSIONS_DIR=$root/cache/extensions
export CUDA_CACHE_PATH=$root/cache/cuda TRITON_CACHE_DIR=$root/cache/triton
export HF_HOME=$root/cache/hf MPLCONFIGDIR=$root/cache/matplotlib NUMBA_CACHE_DIR=$root/cache/numba
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GDAL_PAM_ENABLED=NO
export MAX_JOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_CUDA_ARCH_LIST=12.0
# A visible GPU must be explicitly selected by the caller.
export CUDA_VISIBLE_DEVICES="${WORLDENGINE_GPU:-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec "$@"
