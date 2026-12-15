#!/usr/bin/env bash
# Run after completion. Check the current checkpoint even for an already frozen export.
set -euo pipefail
cd "$(dirname "$0")/../.."
config=${1:?V5-C config}
best=${2:?V5-C best.ckpt}
out=${3:?V5-C navtest directory}
work=work_dirs/e2e/navsim_v5c_scratch
# Reuse the open file description held across training and acceptance.
if [[ ! /proc/self/fd/9 -ef "$work/launch.lock" ]]; then
    exec 9>>"$work/launch.lock"
fi
flock -n 9
echo "$$" > "$work/accept.pid"
export HF_HUB_OFFLINE=1
trap 'status=$?; echo "$status" > "$work/accept.exit"' EXIT
test "$best" -ef "$work/train/best.ckpt"
test "$(cat "$work/train.exit")" = 0
test ! -e "$work/train/stop_status.json"
test -s "$work/train/completed.json"
v2=work_dirs/navsim/epdms_navtest/metric_cache
args=(--config "$config" --ckpt "$best" --out "$out"
      --v1 work_dirs/navsim/metric_cache/navtest --v2 "$v2"
      --meta eval_results/e2e/navsim_depth_scorer/navtest_metadata.npz)
stage() {
    echo "$1" > "$work/accept.stage"
    echo "$(date -Ins) $1"
}
cpu() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    "$@"
)
stage verify
cpu python -Bu -m env.e2e.v5c_navtest check "${args[@]}"
if [[ ! -f "$out/frozen.json" ]]; then
    stage export
    bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 \
        -m env.e2e.v5c_navtest export "${args[@]}"
fi
stage pdms
cpu python -Bu -m env.e2e.v5c_navtest score_v1 "${args[@]}"
stage epdms
cpu python -Bu -m env.e2e.v5c_navtest check "${args[@]}"
epdms() {
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
    python -Bu -m env.e2e.navsim_epdms --cache "$v2" --predictions "$out/predictions.npz" --out "$out" --workers 44
    python -B -m env.e2e.navsim_epdms_reference --cache "$v2" --out "$out" --work "$out/reference"
}
cpu epdms
stage val_oracle
cpu python -Bu -m env.e2e.v5c_val oracle --path "$config"
stage summarize
cpu python -Bu -m env.e2e.v5c_navtest summarize "${args[@]}"
stage complete
