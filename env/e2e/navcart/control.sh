#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
localdir=onnx/models/V4L-Navcart
root='cd /ada/yjy/DirectE2E && A=work_dirs/e2e/navsim_v4l_navcart/auto && '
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
    ssh -o BatchMode=yes 5090 "${root}"'source env/cuda5090-env.sh && python -Bu -m env.e2e.navcart.pipeline status'
    if flock -n "$localdir/pull.lock" true; then echo 'local pull idle'; else echo 'local pull active'; fi
    tail -n 4 "$localdir/pull.log";;
  logs)
    ssh -o BatchMode=yes 5090 "${root}"'tail -n 4 -F "$A"/{pipeline,watch,cpu}.log work_dirs/e2e/navsim_v4l/train/run.log "$A"/live.log';;
  resume)
    ssh -o BatchMode=yes ppu "${root}"'bash env/e2e/navcart/start.sh cpu'
    ssh -o BatchMode=yes 5090 "${root}"'bash env/e2e/navcart/start.sh main'
    pull;;
  stop)
    ssh -o BatchMode=yes 5090 "${root}"'touch "$A/STOP"'
    mkdir -p "$localdir"; touch "$localdir/STOP";;
  *) echo 'status | logs | resume | stop | pull'; exit 2;;
esac
