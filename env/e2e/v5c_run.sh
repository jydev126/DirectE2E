#!/usr/bin/env bash
# Full training is a separate invocation. No code path builds or modifies the teachers' cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?units, gate, seal, full or resume}
config=configs/e2e/navsim_v5c_latent.json
ckpt=work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
out=work_dirs/e2e/navsim_v5c_latent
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
cpu_tests() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
    python -Bu -m env.e2e.test_v5c -v
)
seal_waiver() {
    # Run in the local checkout. Never regenerate gate, CPU or validation evidence.
    python3 -BS - "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def git(*args):
    return subprocess.check_output(['git', *args])

def digest(data):
    return hashlib.sha256(data).hexdigest()

work = Path(sys.argv[1])
base = '261a725a60386bd83101cf3acfed7c695f472bb5'
revision = git('rev-parse', 'HEAD').decode().strip()
git('merge-base', '--is-ancestor', base, revision)
raw = (work/'gate/summary.json').read_bytes()
gate = json.loads(raw)
if (digest(raw) != '2be481707e630e7c6556dba57e4d532934a85c7cd0a8f6a3bed3306c015aa440'
        or {k for k, v in gate['checks'].items() if not v} != {'veh_stable'}):
    raise ValueError('Not the approved gate')
changes = {}
sources = json.loads((work/'units.json').read_bytes())['sources']
for name, expected in sources.items():
    old, new = (git('show', ref+':'+name) for ref in (base, revision))
    if digest(old) != expected or expected != gate['release'][name] or Path(name).read_bytes() != new:
        raise ValueError('Unverified source: '+name)
    if old != new:
        changes[name] = digest(new)
        # Require the decision, optimizer, data order, update loop and validation math to be identical.
        for marker in (b'def gate_decision(', b'def cache_binding(', b'def compare_batch('):
            if marker in old and old[old.index(marker):].rstrip() != new[new.index(marker):].rstrip():
                raise ValueError('Numerical code changed: '+name)
if set(changes) != {'env/e2e/v5c_'+n for n in ('common.py', 'train.py', 'val.py', 'run.sh')}:
    raise ValueError('Unexpected Stage 3 changes')
record = dict(gate_commit=base, gate_sha256=digest(raw), stage3_commit=revision, changes=changes,
              allow_gate_waiver='veh_stable', approved_by='user',
              reason='User approved a cold-start exception. Vehicle loss rose from 0.161369 to 0.191431 '
                     'but fell 12.18% in the last window and finished below matched V5-B (0.198628).')
dest = work/'waiver.json'
if dest.exists():
    if json.loads(dest.read_bytes()) != record:
        raise ValueError('Existing waiver differs')
else:
    with dest.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
print(revision, digest(dest.read_bytes()))
PY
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
    seal)
        [[ $# == 3 && $2 == --allow-gate-waiver && $3 == veh_stable ]]
        seal_waiver
        exit 0
        ;;
    units)
        test ! -e "$out/gate/iterations.jsonl"
        run_step units cpu_tests
        ;;
    gate)
        test "$(cat "$out/units.exit")" = 0
        test ! -e "$out/gate/iterations.jsonl"
        run_step val_probe "${ddp[@]}" env.e2e.v5c_val batch_probe --path "$config"
        run_step gate "${ddp[@]}" env.e2e.v5c_train --config "$config" --stage gate --ckpt "$ckpt"
        ;;
    full|resume)
        # A read-only shared lock prevents V5-B's exclusive launcher from restarting.
        exec 8<work_dirs/e2e/navsim_v5b_shell/launch.lock
        flock -sn 8
        test "$(cat "$out/units.exit")" = 0
        if [[ $(cat "$out/gate.exit") != 0 ]]; then
            test "$(cat "$out/gate.exit")" = 1
            test -s "$out/waiver.json"
        fi
        test "$(cat "$out/val_probe.exit")" = 0
        test ! -e "$out/train/completed.json"
        flags=()
        if [[ $stage == full ]]; then
            test ! -e "$out/train/iterations.jsonl"
        else
            test -s "$out/train/last.ckpt"
            flags=(--resume)
        fi
        echo "$$" > "$out/pipeline.pid"
        trap 'status=$?; echo "$status" > "$out/pipeline.exit"' EXIT
        mkdir -p "$out/train/tb"
        run_step devices check_idle
        run_step train "${ddp[@]}" env.e2e.v5c_train --config "$config" --stage train --ckpt "$ckpt" "${flags[@]}"
        run_step accept bash env/e2e/v5c_accept.sh "$config" "$out/train/best.ckpt" \
            eval_results/e2e/navsim_v5c_latent/navtest
        ;;
    *) echo 'Unknown V5-C stage' >&2; exit 2 ;;
esac
echo "${stage}_complete" > "$out/stage"
