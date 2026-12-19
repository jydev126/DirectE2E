#!/usr/bin/env bash
set -eo pipefail
source env/cuda5090-env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
V="$PWD/work_dirs/cuda5090/v4"
N="$PWD/work_dirs/navsim_runtime"
export NAVSIM_DEVKIT_ROOT="$N/navsim" OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$N/maps"
export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$PWD/onnx/ort:$NAVSIM_DEVKIT_ROOT:$N/nuplan"
export PYTHONUNBUFFERED=1
case "$1" in
  cpu) shift; export CUDA_VISIBLE_DEVICES=''; exec python -Bu "$@";;
  ddp)
    shift
    if [[ "$1" == env.e2e.navcart.train ]]; then
        shift
        exec bash env/e2e/navcart/start.sh "$@"
    fi
    exec torchrun --standalone --nproc_per_node=8 -m "$@";;
  hard|hard_cpu)
    mode=$1
    shift
    H="$PWD/eval_results/e2e/navsim_navhard_two_stage"
    export NAVSIM_DEVKIT_ROOT="$N/navsim-0a380a9" NAVSIM_EXP_ROOT="$H"
    export PYTHONPATH="$V/native:$H:$NAVSIM_DEVKIT_ROOT:$V/devkit:$V/packages:$PWD:$N/nuplan"
    if [[ $mode == hard_cpu ]]; then export CUDA_VISIBLE_DEVICES=""; exec python -Bu "$@"; fi
    exec torchrun --standalone --nproc_per_node=8 -m "$@";;
esac
exit 2
