#!/usr/bin/env bash
# Independent consumers on the shared filesystem. Each runs once, under its own lock.
set -eo pipefail
cd /ada/yjy/DirectE2E
umask 002
w=work_dirs/e2e/navsim_v4b_road_margin
out=eval_results/e2e/navsim_v4b_road_margin/navtest
a="$w/acceptance"
mode=${1:?expected 5090 or cpu-v2}
[[ $mode == 5090 || $mode == cpu-v2 ]] || exit 2
exec 9>>"$a/$mode.lock"
flock -n 9 || exit 73
echo "$$" > "$a/$mode.pid"
echo running > "$a/$mode.exit"
trap 's=$?; echo "$s" > "$a/$mode.exit"' EXIT
stage() {
    echo "$1" > "$a/$mode.stage"
    echo "$(date -Ins) $1"
}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
export OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
if [[ $mode == 5090 ]]; then
    source env/cuda5090-env.sh
    export V="$PWD/work_dirs/cuda5090/v4"
    export NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim"
    export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan"
    export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$PWD/work_dirs/navsim_runtime/maps"
    export NAVSIM_EXP_ROOT="$PWD/$w" CUBLAS_WORKSPACE_CONFIG=:4096:8
    sha256sum -c "$w/train/source.sha256"
    # On an export retry, leave the finished validation curve and grid intact.
    # Both export and pdms verify the frozen selection before using it.
    if [[ ! -s ${out%/navtest}/calibration.json ]]; then
        stage val_and_calibration
        CUDA_VISIBLE_DEVICES='' python3 -Bu -m env.e2e.v4b_stage2 follow
    fi
    sha256sum -c "$w/train/source.sha256"
    if [[ ! -f $out/frozen.json ]]; then
        stage export
        nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits |
            awk -F, '$1 !~ /RTX 5090/ || $2+0>100 {exit 1} END{if(NR!=8)exit 1}'
        python3 -Bu -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 \
            -m env.e2e.v4b_stage2 export
        stage pdms
        CUDA_VISIBLE_DEVICES='' python3 -Bu -m env.e2e.v4b_stage2 pdms
    fi
else
    stage waiting_for_v1
    until [[ -s $out/frozen.json ]]; do
        if [[ -f $a/5090.exit && $(cat "$a/5090.exit") != running && ! -s $out/frozen.json ]]; then
            echo "V1 pipeline stopped before predictions were frozen" >&2
            exit 1
        fi
        sleep 30
    done
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
    cache=work_dirs/navsim/epdms_navtest/metric_cache
    stage epdms
    python -Bu -m env.e2e.navsim_epdms --cache "$cache" --predictions "$out/predictions.npz" --out "$out" --workers 24
    stage reference
    python -Bu -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$out" --work "$out/reference"
    stage audit
    python -Bu -m env.e2e.v4b_stage2 summarize
fi
stage complete
