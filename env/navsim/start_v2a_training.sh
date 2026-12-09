#!/usr/bin/env bash
# Detached full training only; final PDM/diagnostics require a later user instruction.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
_run_dir="${1:?Usage: start_v2a_training.sh WORK_DIR COMMIT [CONFIG] [CACHE]}"
_snapshot="${2:?Provide the verified training source commit}"
_config="${3:-configs/navsim/bev_planner_v2a.json}"
_cache="${4:-work_dirs/navsim/v2a/cache}"
if [[ ( ! "$_run_dir" = work_dirs/navsim/* && ! "$_run_dir" = work_dirs/e2e/* ) || ! "$_snapshot" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Expected project NAVSIM/E2E work directory and full source commit hash' >&2
    exit 2
fi
mkdir -p "$_run_dir"
exec 9>"$_run_dir/launch.lock"
flock -n 9
if [[ -e "$_run_dir/launcher.pid" || -e "$_run_dir/metrics.jsonl" || -e "$_run_dir/train.log" ]]; then
    echo 'Refusing to overwrite or restart an existing training run' >&2
    exit 2
fi
export DIRECTE2E_TRAIN_COMMIT="$_snapshot"
printf '%s\n' "$_snapshot" > "$_run_dir/source_commit.txt"
nohup setsid bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 \
    -m env.navsim.train --config "$_config" \
    --index work_dirs/navsim/navtrain.sqlite --cache "$_cache" \
    --nuimages ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
    --out "$_run_dir" --full < /dev/null > "$_run_dir/train.log" 2>&1 9>&- &
_launcher_pid=$!
printf '%s\n' "$_launcher_pid" > "$_run_dir/launcher.pid"
printf 'PID=%s\nLOG=%s/%s/train.log\n' "$_launcher_pid" "$PWD" "$_run_dir"
