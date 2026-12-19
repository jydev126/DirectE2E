#!/usr/bin/env bash
# Isolated local services. No system Python fallback or implicit GPU selection.
set -euo pipefail
umask 002
cd "$(dirname "$0")/.."
[[ $PWD == /ada/yjy/DirectE2E ]] || exit 2
export ALPASIM_RUNTIME=$PWD/work_dirs/alpasim_runtime
r=$ALPASIM_RUNTIME
export VIRTUAL_ENV=$r/venv ALPASIM_REPO=$r/src ALPASIM_NUPLAN_ROOT=$PWD/data/alpasim
test -x "$VIRTUAL_ENV/bin/python"
unset LD_PRELOAD PYTHONHOME PPU_SDK DIRECTE2E_PPU_RUNTIME
export HOME=$r/cache/home TMPDIR=$r/tmp XDG_CACHE_HOME=$r/cache
export CARGO_HOME=$r/cache/cargo RUSTUP_HOME=$r/cache/rustup CUDA_HOME=$r/cuda
export PATH="$VIRTUAL_ENV/bin:$CARGO_HOME/bin:$CUDA_HOME/bin:/ada/yjy/.local/bin:/usr/bin:/bin"
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export UV_CACHE_DIR=$r/cache/uv UV_PYTHON_INSTALL_DIR=$r/cache/python PIP_CACHE_DIR=$r/cache/pip
export UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV UV_PYTHON=$VIRTUAL_ENV/bin/python
export TORCH_HOME=$r/cache/torch TORCH_EXTENSIONS_DIR=$r/cache/extensions
export CUDA_CACHE_PATH=$r/cache/cuda TRITON_HOME=$r/cache/triton TRITON_CACHE_DIR=$r/cache/triton
export HF_HOME=$r/cache/hf MPLCONFIGDIR=$r/cache/mpl NUMBA_CACHE_DIR=$r/cache/numba
export GDAL_PAM_ENABLED=NO MAX_JOBS=2 CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_CUDA_ARCH_LIST=12.0 CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR" "$HOME"
read -r driver < /sys/module/nvidia/version
shim=/ada/yjy/.cache-5090/cuda-driver-host/$driver
for lib in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
    test -r "$shim/$lib" || { echo "Missing $shim/$lib" >&2; exit 1; }
done
export LD_LIBRARY_PATH="$shim:$CUDA_HOME/lib64"
# Torch headers used by the gsplat extension transitively include CUDA math headers.
nvidia="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia"
export CPATH="$nvidia/cusparse/include:$nvidia/cublas/include:$nvidia/cusolver/include:$nvidia/curand/include:$nvidia/nvtx/include"
export POLARS_MAX_THREADS=2 RAYON_NUM_THREADS=2
if [[ -n ${ALPASIM_GPU:-} ]]; then
    [[ $ALPASIM_GPU =~ ^[0-7]$ ]] || { echo 'Select exactly one physical GPU' >&2; exit 2; }
    gpu_info=$(nvidia-smi -i "$ALPASIM_GPU" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    IFS=, read -r uuid used util <<<"$gpu_info"
    active=$(nvidia-smi -i "$ALPASIM_GPU" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $active && $uuid == GPU-* && ${used// /} =~ ^[0-9]+$ && ${util// /} == 0 ]] && ((used < 32)) ||
        { echo "GPU is busy or unverified: $gpu_info" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES=$uuid
fi
exec "$@"
