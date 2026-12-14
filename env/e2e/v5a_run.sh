#!/usr/bin/env bash
# Run after sample + gate. No polling: a successful child exit advances the stage.
set -euo pipefail
cd "$(dirname "$0")/../.."
config=${1:?config JSON required}
ckpt=${2:?V4 checkpoint required}
out=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["work_dir"])' "$config")
exec 9>"$out/launch.lock"
flock -n 9
test "$(cat "$out/gate.exit")" = 0
test ! -e "$out/train/iterations.jsonl"
driver=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
stage=full_cache
trap 'status=$?; echo "$status" > "$out/$stage.exit"; echo "$stage exit=$status" >> "$out/pipeline.log"' EXIT
echo "$stage" > "$out/stage"
"${driver[@]}" env.e2e.build_ego3d_cache --config "$config" --stage full >> "$out/full_cache.log" 2>&1
echo 0 > "$out/full_cache.exit"
stage=train
echo "$stage" > "$out/stage"
"${driver[@]}" env.e2e.v5a_train --stage train --config "$config" --ckpt "$ckpt" >> "$out/train.log" 2>&1
echo complete > "$out/stage"
