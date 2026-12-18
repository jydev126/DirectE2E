#!/usr/bin/env bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
umask 002
cfg="$1"; model="$2"; mode="$3"
case $model in
  v4l) out=eval_results/e2e/navsim_v4l/navtest;;
  navcart) out=eval_results/e2e/navsim_v4l_navcart/navtest;;
  *) exit 2;;
esac
case $mode in
  smoke|full)
    exec bash eval_results/e2e/navsim_navhard_two_stage/runtime.sh cpu -m env.e2e.navcart.score "$cfg" "$model" "$mode";;
esac
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
case "$mode" in
  register_navtest|register_navhard)
    export PYTHONPATH="$PYTHONPATH:$PWD/.venv/lib/python3.12/site-packages:/opt/ac2/lib/python3.12/site-packages"
    exec python -BSu -m env.e2e.navcart.register "$cfg" "$model" "${mode#register_}";;
  epdms)
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
    cache=work_dirs/navsim/epdms_navtest/metric_cache
    python -Bu -m env.e2e.navsim_epdms --cache "$cache" --predictions "$out/predictions.npz" --out "$out" --workers 24
    python -Bu -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$out" --work "$out/reference";;
  *) exit 2;;
esac
