#!/usr/bin/env bash
set -eo pipefail
source env/cuda5090-env.sh
V="$PWD/work_dirs/cuda5090/v4"
N="$PWD/work_dirs/navsim_runtime"
T="$PWD/work_dirs/e2e/navsim_v5d_temporal"
export NAVSIM_DEVKIT_ROOT="$N/navsim" OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$N/maps" NAVSIM_EXP_ROOT="$PWD/work_dirs/navsim"
export PYTHONPATH="$T/packages:$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$N/nuplan:$PWD/work_dirs/v5a_runtime/packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_ALLOC_CONF=expandable_segments:True
ulimit -c 0
export CUDA_VISIBLE_DEVICES=''
if [[ ${NAVSIM_SCORE_MODE:-} == hard || ${NAVSIM_SCORE_MODE:-} == epdms ]]; then
    H="$PWD/eval_results/e2e/navsim_navhard_two_stage"
    export NAVSIM_DEVKIT_ROOT="$N/navsim-0a380a9" NAVSIM_EXP_ROOT="$H"
    export PYTHONPATH="$V/native:$H:$NAVSIM_DEVKIT_ROOT:$V/devkit:$V/packages:$PWD:$N/nuplan:$T/packages:$T/v2packages"
    if [[ $NAVSIM_SCORE_MODE == epdms ]]; then export NAVSIM_EXP_ROOT="$PWD/work_dirs/navsim/epdms_navtest"; fi
fi
if [[ "$1" == cpu ]]; then shift; exec python -Bu "$@"; fi
case "$1" in
  0) cards=0,1,2,3 ;;
  1) cards=4,5,6,7 ;;
  *) exit 2 ;;
esac
shift
export EXPECTED_UUIDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$cards" | paste -sd,)
export CUDA_VISIBLE_DEVICES="$EXPECTED_UUIDS"
exec torchrun --standalone --max-restarts=0 --nproc-per-node=4 -m "env.e2e.v4_1.$@"
