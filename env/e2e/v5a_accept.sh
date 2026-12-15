#!/usr/bin/env bash
# One-shot handoff from v5a_run.sh. Use process exit notification on PolarFS.
set -euo pipefail
cd "$(dirname "$0")/../.."
config=${1:?V5-A config}
best=${2:?V5-A best.ckpt}
out=${3:?new navtest output directory}
work=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["work_dir"])' "$config")
exec 8>"$work/accept.lock"
flock -n 8
test ! -e "$out/summary.json"
if [[ -f "$work/accept.exit" ]]; then
    mv "$work/accept.exit" "$work/accept.previous.exit"
fi
stage() {
    printf '%s\n' "$1" > "$work/accept.stage"
    printf '%s %s\n' "$(date -Ins)" "$1"
}
trap 'status=$?; echo "$status" > "$work/accept.exit"' EXIT
stage awaiting_release
if [[ -n ${4:-} ]]; then
    python3 -BS - "$4" "$config" "$work" <<'PY'
import os
from pathlib import Path
import select
import sys

pid, config, work = sys.argv[1:]
proc = Path('/proc') / str(int(pid))
try:
    handle = os.pidfd_open(int(pid))
    argv = (proc / 'cmdline').read_bytes().split(b'\0')
    assert proc.stat().st_uid == os.getuid() and (proc / 'cwd').resolve() == Path.cwd()
    assert argv[1:3] == [b'env/e2e/v5a_run.sh', os.fsencode(config)]
    assert (proc / 'fd/9').samefile(Path(work) / 'launch.lock')
except (ProcessLookupError, FileNotFoundError):
    if not (Path(work) / 'train.exit').is_file():
        raise
else:
    ready = select.poll()
    ready.register(handle, select.POLLIN)
    print('Waiting for launcher exit', pid, flush=True)
    ready.poll()
    os.close(handle)
PY
fi
exec 9>>"$work/launch.lock"
flock -n 9
test "$(cat "$work/full_cache.exit")" = 0
test -s "$work/cache/full_train.json"
test -s "$work/cache/full_val.json"
ddp=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
test -s "$work/train/completed.json"
test "$best" -ef "$work/train/best.ckpt"
test ! -e "$work/train/stop_status.json"
if [[ $(cat "$work/train.exit") != 0 ]]; then
    # A late user instruction can stop a live, previously imported DDP loop
    # at the validation subprocess boundary. Require the exact stop evidence.
    test -s "$work/train/stop_if_epoch_drops.json"
    grep -Fq 'User-requested stop after complete validation, validation exit=90' "$work/train.log"
    grep -Fq 'returned non-zero exit status 90' "$work/train.log"
    grep -Fq '"reason": "user_requested_epoch_drop"' "$work/train/completed.json"
fi
v2=work_dirs/navsim/epdms_navtest/metric_cache
args=(--config "$config" --ckpt "$best" --out "$out"
      --v1 work_dirs/navsim/metric_cache/navtest --v2 "$v2"
      --meta eval_results/e2e/navsim_depth_scorer/navtest_metadata.npz)
if [[ ! -f "$out/frozen.json" ]]; then
    stage export
    "${ddp[@]}" env.e2e.v5a_navtest export "${args[@]}"
fi
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
if [[ ! -f "$out/frozen.json" ]]; then
    stage pdms
    python -u -m env.e2e.v5a_navtest score_v1 "${args[@]}"
fi
stage epdms
(
    export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
    export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
    python -u -m env.e2e.navsim_epdms --cache "$v2" --predictions "$out/predictions.npz" --out "$out" --workers 32
    python -m env.e2e.navsim_epdms_reference --cache "$v2" --out "$out" --work "$out/reference"
)
stage summarize
python -m env.e2e.v5a_navtest summarize "${args[@]}"
stage complete
