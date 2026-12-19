#!/bin/bash
# From /ada/yjy/DirectE2E on ppu. No accelerator or checkpoint access.
set -eo pipefail
umask 002
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
out="$DIRECTE2E_ROOT/eval_results/e2e/p0_v4_audit"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" MPLCONFIGDIR="$out/tmp/mpl" NUMBA_CACHE_DIR="$out/tmp/numba"
mkdir -p "$TMPDIR"
case "$1" in
    prepare|analyse|check|targets) exec nice -n 12 python -Bu "env/e2e/p0_v4_audit/$1.py" "${@:2}" ;;
    *) exit 2 ;;
esac
