#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
localdir=onnx/models/V4L-Navcart
root='cd /ada/yjy/DirectE2E && A=work_dirs/e2e/navsim_v4.1_kinematic/queue && '
pull() {
  mkdir -p "$localdir"
  if flock -n "$localdir/pull.lock" true; then
    if [[ -f $localdir/STOP ]]; then mv "$localdir/STOP" "$localdir/STOP.previous"; fi
    nohup setsid python3 -Bu -m env.e2e.navcart.pull >>"$localdir/pull.log" 2>&1 </dev/null &
  fi
}
case "$1" in
  pull) pull;;
  status)
    ssh -o BatchMode=yes 5090 "${root}"'for k in l n; do if [[ -f $A/$k.json ]]; then cat "$A/$k.json"; else echo "$k pending"; fi; done; tail -n 3 "$A"/worker?.log';;
  logs)
    ssh -o BatchMode=yes 5090 "${root}"'tail -n 4 -F "$A"/worker?.log work_dirs/e2e/navsim_v4.1l{,_navcart}/train/run.log';;
  resume)
    ssh -o BatchMode=yes 5090 "${root}"'test -f "$A/n.json" && id=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"group\"])" "$A/n.json") && [[ $id =~ ^[01]$ ]] && { nohup setsid bash env/e2e/navcart/start.sh resume --group "$id" </dev/null >>"$A/worker$id.log" 2>&1 & }';;
  stop)
    mkdir -p "$localdir"; touch "$localdir/STOP"
    echo "Only the local ONNX transfer is stopped. Training belongs to the shared queue.";;
  *) echo 'status | logs | resume | stop | pull'; exit 2;;
esac
