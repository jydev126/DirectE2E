#!/usr/bin/env bash
# Single unattended chain. No polling or notifications after the 100-update handoff.
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 002
w=work_dirs/e2e/navsim_v5d_surf_field
out=eval_results/e2e/navsim_v5d_surf_field
hard=eval_results/e2e/navsim_navhard_two_stage
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_PAM_ENABLED=NO CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 7>>"$w/chain.lock"
flock -n 7
if [[ ${1:-} == replay ]]; then
    # The original training exit codes are evidence, including on an explicit stop.
    exec 8<work_dirs/e2e/navsim_v5b_shell/launch.lock
    flock -sn 8
    echo $$ >"$w/replay.pid"
    trap 'echo $? >"$w/replay.exit"' EXIT
else
    echo $$ >"$w/chain.pid"
    trap 'echo $? >"$w/chain.exit"' EXIT
    bash env/e2e/v5d_run.sh "${1:-stage2}"
    test "$(cat "$w/train.exit")" = 0
fi
test -s "$w/train/completed.json"
exec 9>>"$w/launch.lock"
flock -n 9
mkdir -p "$w/acceptance"
cpu() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    python -Bu -m env.e2e.v5d.accept "$@"
)
epdms() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
    cache=work_dirs/navsim/epdms_navtest/metric_cache
    python -Bu -m env.e2e.navsim_epdms --cache "$cache" --predictions "$out/navtest/predictions.npz" \
        --out "$out/navtest" --workers 24
    python -Bu -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$out/navtest" --work "$out/navtest/reference"
)
infer() {
    local mode=$1
    bash env/navsim/launch_v2a.sh -Bu -c '
import os, sys
if sys.argv[-1] in ("smoke", "full"):
    old = os.environ["NAVSIM_DEVKIT_ROOT"]
    os.environ["NAVSIM_DEVKIT_ROOT"] = os.environ["NAVSIM_RUNTIME"] + "/navsim-0a380a9"
    os.environ["PYTHONPATH"] = os.environ["PYTHONPATH"].replace(old + ":", os.environ["NAVSIM_DEVKIT_ROOT"] + ":")
    os.environ["NAVSIM_EXP_ROOT"] = os.path.abspath("eval_results/e2e/navsim_navhard_two_stage")
os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv[1:]])
' -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m env.e2e.v5d.accept export "$mode"
}
if [[ ${1:-} == replay ]]; then
    source env/e2e/v5d/replay.sh
    exit 0
fi
cpu lock navtest
for mode in navtest smoke full cross; do
    echo "$(date -Ins) $mode"
    echo "$mode" >"$w/acceptance/stage"
    infer "$mode" >"$w/acceptance/$mode.log" 2>&1
    if [[ $mode == smoke || $mode == full ]]; then
        bash "$hard/runtime.sh" cpu -m env.e2e.v5d.accept score "$mode" >>"$w/acceptance/$mode.log" 2>&1
    else
        cpu score "$mode" >>"$w/acceptance/$mode.log" 2>&1
        if [[ $mode == navtest ]]; then
            epdms >>"$w/acceptance/$mode.log" 2>&1
        fi
    fi
done
echo complete >"$w/acceptance/stage"
