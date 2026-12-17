#!/usr/bin/env bash
set -eo pipefail
cd /ada/yjy/DirectE2E
umask 002
mode=$2
[[ $mode == smoke || $mode == full ]]
if [[ $1 == export ]]; then
    source env/cuda5090-env.sh
    export V="$PWD/work_dirs/cuda5090/v4" NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim-0a380a9"
    export H="$PWD/eval_results/e2e/navsim_navhard_two_stage"
    export PYTHONPATH="$V/native:$H:$NAVSIM_DEVKIT_ROOT:$V/devkit:$V/packages:$PWD:$PWD/work_dirs/navsim_runtime/nuplan"
    export OPENSCENE_DATA_ROOT=/dataset/yjy/navsim NAVSIM_EXP_ROOT="$H" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$PWD/work_dirs/navsim_runtime/maps"
    sha256sum -c work_dirs/e2e/navsim_v4b_road_margin/train/source.sha256
    nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits |
        awk -F, '$1 !~ /RTX 5090/ || $2+0>100 {exit 1} END{if(NR!=8)exit 1}'
    python3 -Bu -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 -m env.e2e.v4b_hard export "$mode"
    CUDA_VISIBLE_DEVICES='' python3 -Bu -m env.e2e.v4b_hard freeze "$mode"
    out=eval_results/e2e/navsim_v4b_road_margin/navhard/$mode
    chgrp yjy_shared "$out" "$out/default" "$out/calibrated"
elif [[ $1 == score ]]; then
    export TQDM_DISABLE=1
    bash eval_results/e2e/navsim_navhard_two_stage/runtime.sh cpu -m env.e2e.v4b_hard score "$mode" "$3" "${4:-20}"
else
    exit 2
fi
