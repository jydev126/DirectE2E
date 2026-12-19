# Sourced only by stage2.sh replay, with chain and launch locks held.
replay_cpu() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    python -Bu -m env.e2e.v5d.replay "$@"
)
epoch=$(replay_cpu check | tail -1)
[[ $epoch =~ ^[1-9][0-9]*$ ]]
echo "Locked validation best epoch $epoch"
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
register_split() {
    bash env/evaluation/research.sh index --run "$1" --split "$2"
    bash env/evaluation/research.sh verify --run "$1" --split "$2"
}
validation() {
    replay_cpu val
    register_split "v5d-ep$epoch" val
}
test_split() {
    infer navtest
    cpu score navtest
    epdms &
    local ref=$! status=0
    replay_cpu navtest &
    local oracle=$!
    wait "$ref" || status=1
    wait "$oracle" || status=1
    (( status == 0 ))
    register_split v5d navtest
}
hard_split() {
    local mode
    for mode in smoke full; do
        infer "$mode"
        bash "$hard/runtime.sh" cpu -m env.e2e.v5d.accept score "$mode"
    done
    register_split v5d navhard
}
pids=()
for branch in test_split hard_split validation; do
    (
        trap 'echo $? >"$w/acceptance/$branch.exit"' EXIT
        echo "$(date -Ins) $branch epoch=$epoch"
        "$branch"
    ) >"$w/acceptance/$branch.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
