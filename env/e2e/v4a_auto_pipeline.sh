#!/usr/bin/env bash
# Server entry. Only this job's private lock is used.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=work_dirs/e2e/navsim_v4a
auto="$out/auto"
mkdir -p "$auto"
export CUDA_VISIBLE_DEVICES=4,5,6,7 GLOO_SOCKET_IFNAME=lo CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
if (( $# == 0 )); then set -- start; fi
case "$1" in
    cpu-v1|cpu-v2)
        source env/navsim-env.sh
        export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
        if [[ "$1" = cpu-v2 ]]; then
            export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
            export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
            export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
            export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/$out/v2_val"
        fi
        shift
        exec python -Bu "$@"
        ;;
    start-reviewed|start|run)
        exec 9>>"$out/launch.lock"
        flock -n 9 || { echo 'V4-A lock is held' >&2; exit 73; }
        if [[ "$1" = start-reviewed ]]; then
            test -s "$auto/automatic_stop/decision.json"
            test -s "$out/gate_frozen/summary.json"
            test ! -e "$out/gate_stage4"
            test ! -e work_dirs/e2e/navsim_v4a_frozen
            test ! -e eval_results/e2e/navsim_v4a_frozen
            unset GLOO_SOCKET_IFNAME
            job=(python3 -Bu -m env.e2e.v4a_pipeline --reviewed-frozen)
        elif [[ -e "$auto/state.json" || -e "$out/gate_frozen" || -e "$out/gate_stage4" ]]; then
            echo 'Refusing to overwrite an existing pipeline or gate' >&2
            exit 73
        else
            job=(nice -n 5 python3 -Bu -m env.e2e.v4a_pipeline)
        fi
        if [[ "$1" != run ]]; then
            nohup setsid "${job[@]}" </dev/null >>"$auto/pipeline.log" 2>&1 &
            echo "$!"
        else
            exec "${job[@]}" >>"$auto/pipeline.log" 2>&1
        fi
        ;;
    *) echo 'Usage: bash env/e2e/v4a_auto_pipeline.sh start-reviewed|start|run' >&2; exit 2 ;;
esac
