#!/usr/bin/env bash
# Full training is a separate invocation. The V5-B cache remains read-only.
set -euo pipefail
umask 002
cd "$(dirname "$0")/../.."
stage=${1:?units, stage1, stage2 or resume}
out=work_dirs/e2e/navsim_v5d_surf_field
mkdir -p "$out"
exec 9>>"$out/launch.lock"
flock -n 9
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
ddp=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
run_step() {
    local name=$1 status=0
    shift
    echo "$name" > "$out/stage"
    echo "$(date -Ins) starting $name"
    "$@" >> "$out/$name.log" 2>&1 || status=$?
    echo "$status" > "$out/$name.exit"
    echo "$(date -Ins) $name exit=$status"
    return "$status"
}
cpu() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
    python -Bu -m "env.e2e.$1"
)
reserve_devices() {
    # Hold a shared read-only lock to exclude the V5-B launcher.
    exec 8<work_dirs/e2e/navsim_v5b_shell/launch.lock
    flock -sn 8
    run_step devices check_idle
}
check_idle() {
    bash env/navsim/launch_v2a.sh -B - <<'PY'
import json
from pathlib import Path
import torch
from env.navsim.device_guard import initialize_guard, verify_device_nodes

initialize_guard()
expected = json.loads(Path('work_dirs/navsim/v2a/physical_device_guard.json').read_text())['per_rank']
for i in range(4):
    uuid = str(torch.cuda.get_device_properties(i).uuid)
    free, total = torch.cuda.mem_get_info(i)
    print(i+4, uuid, free, total, flush=True)
    if (expected[i]['physical'], expected[i]['uuid']) != (i+4, uuid) or free < total:
        raise RuntimeError('Unexpected device mapping or occupied PPU')
print(verify_device_nodes())
PY
}
case "$stage" in
    units)
        run_step units cpu test_v5d
        ;;
    stage1|stage2|resume)
        test "$(cat "$out/units.exit")" = 0
        echo "$$" > "$out/$stage.pid"
        trap 'status=$?; echo "$status" > "$out/$stage.exit"' EXIT
        if [[ $stage == stage1 ]]; then
            test ! -e "$out/gate/iterations.jsonl"
            reserve_devices
            run_step gate_cache "${ddp[@]}" env.e2e.build_v5d_cache gate
            run_step coverage cpu v5d_coverage
            run_step gate "${ddp[@]}" env.e2e.v5d_train gate
        else
            test "$(cat "$out/stage1.exit")" = 0
            test ! -e "$out/train/completed.json"
            reserve_devices
            flags=()
            if [[ $stage == stage2 ]]; then
                test ! -e "$out/train/iterations.jsonl"
                run_step full_cache "${ddp[@]}" env.e2e.build_v5d_cache full
            else
                test -s "$out/train/last.ckpt"
                flags=(--resume)
            fi
            run_step train "${ddp[@]}" env.e2e.v5d_train train "${flags[@]}"
        fi
        ;;
    *) echo 'Unknown V5-D stage' >&2; exit 2 ;;
esac
echo "${stage}_complete" > "$out/stage"
