#!/usr/bin/env bash
# The gate always stops. Only the explicit Stage 3 launch chains training and acceptance.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?units, gate, seal, batch_probe, benchmark, full or resume}
config=${2:?V5-B config}
ckpt=${3:?V4 epoch 8 checkpoint}
out=work_dirs/e2e/navsim_v5b_shell
mkdir -p "$out"
exec 9>>"$out/launch.lock"
flock -n 9
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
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
seal() {
    # Run in the clean local Git checkout, then deploy only the signed-off source hashes and code.
    python3 -BS - "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def git(*args):
    return subprocess.check_output(['git', *args])

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

out = Path(sys.argv[1])
snapshot = '4df356e65e135805d40d58e0a917f7d7c71b7b0e'
revision = git('rev-parse', 'HEAD').decode().strip()
if git('status', '--porcelain'):
    raise RuntimeError('Commit the V5-B source tree before sealing it')
git('merge-base', '--is-ancestor', snapshot, revision)
baseline = json.loads((out/'units.json').read_text())['sources']
sources = {}
for file, old_sha in baseline.items():
    old, new = (git('show', ref+':'+file) for ref in (snapshot, revision))
    if digest(old) != old_sha or new != Path(file).read_bytes():
        raise ValueError('Source tree drift: '+file)
    sources[file] = digest(new)
    # Preserve all numerical image/geometry ops, the planner and the training math.
    if file.endswith('/build_v5b_cache.py'):
        if not new.startswith(old.split(b'def build_shard(')[0]):
            raise ValueError('Teacher or preprocessing changed')
    if file.endswith('/v5b_train.py'):
        for start, end in [(b'def build(cfg, ckpt)', b'def require_gate'),
                           (b'    for epoch in range(', b'        if validate(')]:
            if old.split(start)[1].split(end)[0] != new.split(start)[1].split(end)[0]:
                raise ValueError('Training calculation changed')
changed = sorted(k for k in baseline if baseline[k] != sources[k])
gate = digest((out/'gate/summary.json').read_bytes())
payload = dict(snapshot=snapshot, revision=revision, sources=sources, changed=changed, gate=gate)
dest = out/'stage3.json'
if dest.exists() and json.loads(dest.read_text()) != payload:
    raise ValueError('Existing local deployment manifest differs')
dest.write_text(json.dumps(payload, indent=2)+'\n')
print(revision, digest(dest.read_bytes()), changed)
PY
}
cpu_check() (
    source env/navsim-env.sh
    export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
    python -Bu -m env.e2e.build_v5b_cache --config "$config" --stage verify
)
case "$stage" in
    seal) seal; exit 0 ;;
    units)
        test ! -e "$out/gate/summary.json"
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
    batch_probe)
        test ! -e "$out/train/iterations.jsonl"
        run_step val_probe "${ddp[@]}" env.e2e.v5b_val batch_probe --path "$config"
        ;;
    benchmark)
        test "$(cat "$out/gate.exit")" = 0
        test ! -e "$out/cache/benchmark.json"
        test ! -e "$out/train/iterations.jsonl"
        run_step benchmark "${ddp[@]}" env.e2e.build_v5b_cache --config "$config" --stage benchmark
        ;;
    full|resume)
        test "$(cat "$out/gate.exit")" = 0
        test "$(cat "$out/benchmark.exit")" = 0
        test -s "$out/val_probe.json"
        test "$config" -ef configs/e2e/navsim_v5b_shell.json
        test "$ckpt" -ef work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
        test ! -e "$out/train/completed.json"
        mkdir -p "$out/train/tb"
        echo "$$" > "$out/pipeline.pid"
        trap 'status=$?; echo "$status" > "$out/pipeline.exit"' EXIT
        flags=()
        if [[ $stage == full ]]; then
            test ! -e "$out/train/iterations.jsonl"
            run_step full_cache "${ddp[@]}" env.e2e.build_v5b_cache --config "$config" --stage full
        else
            test "$(cat "$out/full_cache.exit")" = 0
            test -s "$out/train/last.ckpt"
            flags=(--resume)
        fi
        run_step verify_cache cpu_check
        run_step train "${ddp[@]}" env.e2e.v5b_train --config "$config" --stage train --ckpt "$ckpt" "${flags[@]}"
        run_step accept bash env/e2e/v5b_accept.sh "$config" "$out/train/best.ckpt" \
            eval_results/e2e/navsim_v5b_shell/navtest
        ;;
    *) echo 'Unknown V5-B stage' >&2; exit 2 ;;
esac
echo "${stage}_complete" > "$out/stage"
