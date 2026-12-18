#!/bin/bash
# From project root on ppu, CPU only. Each stage is independently restartable.
set -eo pipefail
umask 002
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
if [[ $1 != road* ]]; then
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
fi
mkdir -p work_dirs/e2e/frozen64 eval_results/e2e/frozen64
exec nice -n 12 python -Bu -m "env.e2e.frozen64_${1}" "${@:2}"
