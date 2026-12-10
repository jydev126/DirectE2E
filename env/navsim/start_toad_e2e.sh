#!/usr/bin/env bash
# Detached 4-shard TOAD (CEM using our OWN frozen navsim_base scorer) full navtest inference + official PDMS scoring on physical PPU 4-7.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
_out="${1:?Usage: bash env/navsim/start_toad_e2e.sh OUT_DIR [CKPT]}"
_ckpt="${2:-work_dirs/e2e/navsim_base_train/epoch_8.pth}"
mkdir -p "$_out"
if [[ -e "$_out/launcher.pid" || -e "$_out/verified.json" ]]; then
    echo "Refusing to overwrite existing TOAD-E2E run in $_out" >&2
    exit 2
fi

nohup setsid bash -c '
set -euo pipefail
_out="$1"
_ckpt="$2"
_pids=()
for s in 0 1 2 3; do
    bash env/navsim/launch_v2a.sh -m env.navsim.toad_e2e \
        --mode full_shard \
        --ckpt "$_ckpt" \
        --out "$_out" \
        --shard-idx "$s" \
        --num-shards 4 \
        --local-device "$s" \
        --scorer-variant last_layer \
        --sample-space controls \
        --cem-iterations 5 \
        --cem-samples 64 \
        --seed 2 > "$_out/shard_${s}.log" 2>&1 &
    _pids+=($!)
done
_fail=0
for pid in "${_pids[@]}"; do
    if ! wait "$pid"; then
        _fail=1
    fi
done
if [[ "$_fail" -ne 0 ]]; then
    echo "TOAD-E2E inference failed" > "$_out/failed.txt"
    exit 1
fi
source env/navsim-env.sh
python -m env.navsim.toad_e2e \
    --mode merge_score \
    --out "$_out" \
    --num-shards 4 \
    --scorer-variant last_layer \
    --sample-space controls \
    --cem-iterations 5 \
    --cem-samples 64 \
    --score-workers 16 > "$_out/score.log" 2>&1
' _ "$_out" "$_ckpt" < /dev/null > "$_out/pipeline.log" 2>&1 &

_pid=$!
printf '%s\n' "$_pid" > "$_out/launcher.pid"
printf 'PID=%s\nOUT=%s/%s\n' "$_pid" "$PWD" "$_out"
