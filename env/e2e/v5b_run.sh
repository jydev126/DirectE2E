#!/usr/bin/env bash
# One explicitly requested stage per invocation. Never advance from gate into training.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?units, gate, full or resume}
config=${2:?V5-B config}
ckpt=${3:?V4 epoch 8 checkpoint}
out=work_dirs/e2e/navsim_v5b_shell
mkdir -p "$out"
exec 9>>"$out/launch.lock"
flock -n 9
export HF_HUB_OFFLINE=1
ddp=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
run_step() {
    local name=$1
    shift
    echo "$name" > "$out/stage"
    echo "$(date -Ins) starting $name"
    local status=0
    "$@" >> "$out/$name.log" 2>&1 || status=$?
    echo "$status" > "$out/$name.exit"
    echo "$(date -Ins) $name exit=$status"
    return "$status"
}
cpu_tests() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
    python -B -m env.e2e.test_v5b -v
)
case "$stage" in
    units)
        test "$config" -ef configs/e2e/navsim_v5b_shell.json
        test "$ckpt" -ef work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
        run_step units cpu_tests
        ;;
    gate)
        test "$(cat "$out/units.exit")" = 0
        test ! -e "$out/gate/iterations.jsonl"
        run_step gate_cache "${ddp[@]}" env.e2e.build_v5b_cache --config "$config" --stage gate
        run_step gate "${ddp[@]}" env.e2e.v5b_train --config "$config" --stage gate --ckpt "$ckpt"
        ;;
    full|resume)
        test "$(cat "$out/gate.exit")" = 0
        flags=()
        if [[ $stage == full ]]; then
            test ! -e "$out/train/iterations.jsonl"
            run_step full_cache "${ddp[@]}" env.e2e.build_v5b_cache --config "$config" --stage full
        else
            test "$(cat "$out/full_cache.exit")" = 0
            test -s "$out/train/last.ckpt"
            flags=(--resume)
        fi
        run_step train "${ddp[@]}" env.e2e.v5b_train --config "$config" --stage train --ckpt "$ckpt" "${flags[@]}"
        ;;
    *) echo 'Unknown V5-B stage' >&2; exit 2 ;;
esac
echo "${stage}_complete" > "$out/stage"
