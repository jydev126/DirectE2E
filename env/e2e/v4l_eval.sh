#!/usr/bin/env bash
# CPU scoring runs under the existing NAVSIM v2 environment on the shared host.
set -eo pipefail
W=work_dirs/e2e/navsim_v4l
E=eval_results/e2e/navsim_v4l
Q="$W/acceptance"
H=eval_results/e2e/navsim_navhard_two_stage
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
umask 002
# Only the adopted 5090 parent delegates its future evaluation. Its original
# CPU companion will exit on run.exit, without receiving a legacy ready file.
if [[ $# == 0 && $PPID == 2750477 && -f work_dirs/e2e/navsim_v4l_navcart/auto/handoff.json ]]; then
    echo "V4-L evaluation delegated to navcart pipeline"
    exit 0
fi
if [[ ${1:-} == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
    exec 8>>"$Q/cpu.lock"
    flock -n 8
    echo $$ >"$Q/cpu.pid"
    trap 'echo $? >"$Q/cpu.exit"' EXIT
    for mode in navtest smoke full; do
        until [[ -f "$Q/$mode.ready" ]]; do
            [[ ! -f "$W/run.exit" ]] || exit 1
            sleep 30
        done
        if [[ $mode == navtest ]]; then
            (
                source env/navsim-env.sh
                export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
                export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
                export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
                export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
                export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
                cache=work_dirs/navsim/epdms_navtest/metric_cache
                python -Bu -m env.e2e.navsim_epdms --cache "$cache" --predictions "$E/navtest/predictions.npz" --out "$E/navtest" --workers 24
                python -Bu -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$E/navtest" --work "$E/navtest/reference"
            )
        else
            bash "$H/runtime.sh" cpu -m env.e2e.v4l_score "$mode"
        fi
        touch "$Q/$mode.passed"
    done
    exit 0
fi

source env/cuda5090-env.sh
export V="$PWD/work_dirs/cuda5090/v4" OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
export NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim"
export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$PWD/work_dirs/navsim_runtime/maps"
for mode in navtest smoke full; do
    if [[ $mode != navtest ]]; then
        export NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim-0a380a9" NAVSIM_EXP_ROOT="$PWD/$H"
        export PYTHONPATH="$V/native:$PWD/$H:$NAVSIM_DEVKIT_ROOT:$V/devkit:$V/packages:$PWD:$PWD/work_dirs/navsim_runtime/nuplan"
        out="$E/navhard/$mode"
    else
        out="$E/navtest"
    fi
    mkdir -p "$out"
    chgrp yjy_shared "$out"
    chmod g+rws "$out"
    torchrun --nproc_per_node=8 -m env.e2e.v4l_export --mode "$mode" --checkpoint "$W/train/best.pth" >"$Q/$mode.log" 2>&1
    if [[ $mode == navtest ]]; then
        CUDA_VISIBLE_DEVICES='' python -Bu -m env.e2e.v4l_score navtest >>"$Q/$mode.log" 2>&1
    fi
    touch "$Q/$mode.ready"
    until [[ -f "$Q/$mode.passed" ]]; do
        [[ ! -f "$Q/cpu.exit" ]] || test -f "$Q/$mode.passed"
        sleep 15
    done
done
