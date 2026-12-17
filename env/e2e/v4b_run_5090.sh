#!/usr/bin/env bash
# Launch V4-B Stage 0 unit tests, Stage 1 100-step gate, or Stage 2 full training on ssh 5090.
set -euo pipefail

MODE="${1:-}"
if [[ -z "$MODE" ]]; then
    echo "Usage: bash env/e2e/v4b_run_5090.sh {unit|gate|train} [extra args...]" >&2
    exit 1
fi
shift || true

cd /ada/yjy/DirectE2E
source env/cuda5090-env.sh

export V="$PWD/work_dirs/cuda5090/v4"
export NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim"
export OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
export CUBLAS_WORKSPACE_CONFIG=:4096:8

CONFIG="configs/e2e/navsim_v4b_road_margin.json"
NUIMAGES="$(ls ckpts/cascade*.pth | head -n1)"
WORK="work_dirs/e2e/navsim_v4b_road_margin"
mkdir -p "$WORK"

case "$MODE" in
    unit)
        python3 -u env/tests/test_v4b_road_margin.py \
            --config "$CONFIG" \
            --out "$WORK/stage0_units.json" "$@"
        ;;
    gate)
        NPROC="${NPROC:-8}"
        python3 -m torch.distributed.run --standalone --nproc-per-node="$NPROC" \
            env/e2e/v4b_train.py \
            --config "$CONFIG" \
            --nuimages "$NUIMAGES" \
            --stage gate "$@"
        ;;
    train)
        NPROC="${NPROC:-8}"
        python3 -m torch.distributed.run --standalone --nproc-per-node="$NPROC" \
            env/e2e/v4b_train.py \
            --config "$CONFIG" \
            --nuimages "$NUIMAGES" \
            --stage train "$@"
        ;;
    *)
        echo "Unknown mode: $MODE (expected unit|gate|train)" >&2
        exit 1
        ;;
esac
