#!/usr/bin/env bash
# From project root on 5090. Stop at the first failure and never reuse a stale gate.
set -eo pipefail
source env/cuda5090-env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
W=work_dirs/e2e/navsim_v4l
mkdir -p "$W"/{gate_100,train}
exec 9>>"$W/run.lock"
flock -n 9
test ! -e "$W/train/epoch_1.pth"
test ! -e "$W/gate_100/summary.json"
if [[ -e "$W/run.exit" ]]; then
    mv "$W/run.exit" "$W/run.$(cat "$W/run.pid").exit"
    mv "$W/gate_100/run.log" "$W/gate_100/run.$(cat "$W/run.pid").log"
fi
echo $$ >"$W/run.pid"
trap 'echo $? >"$W/run.exit"' EXIT
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits |
    awk -F, '$1 !~ /RTX 5090/ || $2+0>100 {exit 1} END{if(NR!=8)exit 1}'
sha256sum configs/e2e/navsim_v4l.json env/e2e/v4l_{gate,train,val,data,runtime}.py env/e2e/v4a_val.py mmdet3d/models/{navsim_planner_v4l,necks/fpn}.py >"$W/source.sha256"
torchrun --nproc_per_node=8 -m env.e2e.v4l_gate >"$W/gate_100/run.log" 2>&1
python - "$W/gate_100/summary.json" <<'PY'
import json, math, sys
s = json.load(open(sys.argv[1]))
b = s['blind_drive']
print(s, flush=True)
assert s['passed'] and s['updates'] == 100 and len(s['ranks']) == 8
assert s['total_last20'] < s['total_first20'] and s['depth_last20'] < s['depth_first20']
assert b['n'] == 32 and b['front_max_disp_m'] >= 1 and b['all_max_disp_m'] >= 5
assert 0 < s['max_peak_alloc_gib'] < 30 and 0 < s['median_s_per_iter'] < math.inf
PY
sha256sum -c "$W/source.sha256"
torchrun --nproc_per_node=8 -m env.e2e.v4l_train >"$W/train/run.log" 2>&1
sha256sum -c "$W/source.sha256"
bash env/e2e/v4l_eval.sh
