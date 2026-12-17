#!/usr/bin/env bash
# Source from /ada/yjy/DirectE2E on the 8x RTX 5090 server (ssh 5090).
# Keeps PyTorch cu128 (.venv-5090) and caches isolated from PPU (.venv / .cache).

_directe2e_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DIRECTE2E_ROOT="$_directe2e_root"

# Shared-folder hygiene across ppu (uid 1002) and 5090 (uid 1004)
umask 002
if ! id -G 2>/dev/null | tr ' ' '\n' | grep -qx '2000'; then
    echo "[cuda5090-env] WARNING: group yjy_shared (GID 2000) not active in this session." >&2
    echo "[cuda5090-env] If the pod restarted, run: sudo groupadd -g 2000 yjy_shared && sudo usermod -aG yjy_shared yjy" >&2
fi

# Never inherit PPU or /opt/ac2 (CUDA 13.0 forward-compat breaks on RTX 5090 driver 570)
unset PPU_SDK DIRECTE2E_PPU_RUNTIME LD_PRELOAD TORCH_CUDA_ARCH_LIST

# uv pip otherwise discovers the shared PPU .venv even with Python on PATH.
export VIRTUAL_ENV="$DIRECTE2E_ROOT/.venv-5090"
export PATH="$VIRTUAL_ENV/bin:/ada/yjy/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONPATH="$DIRECTE2E_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

# Isolated caches on /ada/yjy/.cache-5090 (avoid lock/permission conflicts with ppu's .cache)
export XDG_CACHE_HOME="/ada/yjy/.cache-5090"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TRITON_HOME="$XDG_CACHE_HOME/triton"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton-autotune"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export TMPDIR="$DIRECTE2E_ROOT/temp/cuda5090"

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$UV_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" || return 1

# The container's 580 compat links cause CUDA error 804 (libcuda) and a
# segfault during NCCL init (PTX JIT). Match the loaded kernel module exactly.
_directe2e_cuda_driver() {
    local version shim name target libdir=/usr/lib/x86_64-linux-gnu
    if ! read -r version < /sys/module/nvidia/version || [[ ! $version =~ ^[0-9.]+$ ]]; then
        echo "[cuda5090-env] Cannot identify the NVIDIA kernel driver." >&2
        return 1
    fi
    shim="$XDG_CACHE_HOME/cuda-driver-host/$version"
    mkdir -p "$shim" || return 1
    for name in libcuda.so libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
        target="$libdir/${name%%.so*}.so.$version"
        if [[ ! -r $target ]]; then
            echo "[cuda5090-env] Missing host driver library: $target" >&2
            return 1
        fi
        if [[ ! $shim/$name -ef $target ]]; then
            ln -sfnT "$target" "$shim/$name" || return 1
        fi
    done
    if [[ ${LD_LIBRARY_PATH:-}: != "$shim:"* ]]; then
        export LD_LIBRARY_PATH="$shim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}
_directe2e_cuda_driver || return 1
unset -f _directe2e_cuda_driver
unset _directe2e_root
