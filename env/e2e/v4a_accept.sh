#!/usr/bin/env bash
set -eo pipefail
cd /ada/yjy/DirectE2E
umask 002
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 GDAL_PAM_ENABLED=NO
w=work_dirs/e2e/navsim_v4a_bnfix_frozen/ep9_eval
out=eval_results/e2e/navsim_v4a_bnfix_frozen/navtest
hard=eval_results/e2e/navsim_navhard_two_stage
mkdir -p "$w"
case "$1" in
    navtest|smoke|full)
        exec 9>>"$w/export.lock"
        flock -n 9
        bash env/navsim/launch_v2a.sh -Bu -m env.e2e.v4a_devices frozen "$w/$1.devices.json"
        bash env/navsim/launch_v2a.sh -Bu -c '
import os, sys
if sys.argv[-1] != "navtest":
    old = os.environ["NAVSIM_DEVKIT_ROOT"]
    os.environ["NAVSIM_DEVKIT_ROOT"] = os.environ["NAVSIM_RUNTIME"] + "/navsim-0a380a9"
    os.environ["PYTHONPATH"] = os.environ["PYTHONPATH"].replace(old + ":", os.environ["NAVSIM_DEVKIT_ROOT"] + ":")
    os.environ["NAVSIM_EXP_ROOT"] = os.path.abspath("eval_results/e2e/navsim_navhard_two_stage")
os.environ["PYTHONPATH"] = os.path.abspath("work_dirs/v5a_runtime/packages") + ":" + os.environ["PYTHONPATH"]
os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv[1:]])
' -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m env.e2e.v4a_export "$1"
        ;;
    pdms)
        bash env/e2e/v4a_auto_pipeline.sh cpu-v1 -m env.e2e.v4a_score pdms
        ;;
    epdms)
        source env/navsim-env.sh
        export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
        export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
        export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
        export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
        export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
        cache=work_dirs/navsim/epdms_navtest/metric_cache
        python -Bu -m env.e2e.navsim_epdms --cache "$cache" --predictions "$out/predictions.npz" --out "$out" --workers 24
        python -Bu -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$out" --work "$out/reference"
        ;;
    score-smoke|score-full)
        bash "$hard/runtime.sh" cpu -m env.e2e.v4a_score "${1#score-}"
        ;;
    *) exit 2 ;;
esac
