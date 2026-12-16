#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=work_dirs/e2e/navsim_v4a
mkdir -p "$out"
exec 9>>"$out/launch.lock"
flock -n 9
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "${1:-}" in
    units)
        test ! -e "$out/gate/iterations.jsonl"
        args=(-m env.e2e.test_v4a)
        ;;
    gate)
        test "$(cat "$out/units.exit")" = 0
        test ! -e "$out/gate/iterations.jsonl"
        export GLOO_SOCKET_IFNAME=lo CUBLAS_WORKSPACE_CONFIG=:4096:8
        args=(-m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m env.e2e.v4a_gate)
        ;;
    *) echo "Only units and gate are supported" >&2; exit 2 ;;
esac
status=0
echo running > "$out/$1.exit"
# launch_v2a resets PYTHONPATH. Select the local timm before mmdet imports it,
# and propagate the same path to every torchrun worker.
bash env/navsim/launch_v2a.sh -Bu -c '
import os, sys
os.environ["PYTHONPATH"] = os.path.abspath("work_dirs/v5a_runtime/packages") + ":" + os.environ["PYTHONPATH"]
os.execv(sys.executable, [sys.executable, "-Bu", *sys.argv[1:]])
' "${args[@]}" > "$out/$1.log" 2>&1 || status=$?
echo "$status" > "$out/$1.exit"
exit "$status"
