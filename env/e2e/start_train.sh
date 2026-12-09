#!/usr/bin/env bash
# Detached 4-PPU (physical 4,5,6,7 only) full training launcher for configs/e2e/nuscenes_base.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
_run_dir="${1:?Usage: bash env/e2e/start_train.sh WORK_DIR [CACHE_DIR] [CONFIG]}"
_cache_dir="${2:-work_dirs/e2e/nuscenes_cache}"
_config="${3:-configs/e2e/nuscenes_base.json}"
if [[ ! "$_run_dir" = work_dirs/e2e/* ]]; then
    echo 'Expected output directory under work_dirs/e2e/' >&2
    exit 2
fi
mkdir -p "$_run_dir"
exec 9>"$_run_dir/launch.lock"
flock -n 9
if [[ -e "$_run_dir/launcher.pid" || -e "$_run_dir/metrics.jsonl" || -e "$_run_dir/train.log" ]]; then
    echo 'Refusing to overwrite or restart an existing training run' >&2
    exit 2
fi
nohup setsid bash env/e2e/launch.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 \
    -m env.e2e.train_nuscenes --config "$_config" \
    --data-root data/nuscenes \
    --cache "$_cache_dir" \
    --nuimages ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
    --out "$_run_dir" < /dev/null > "$_run_dir/train.log" 2>&1 9>&- &
_pid=$!
printf '%s\n' "$_pid" > "$_run_dir/launcher.pid"
printf 'PID=%s\nLOG=%s/%s/train.log\n' "$_pid" "$PWD" "$_run_dir"
