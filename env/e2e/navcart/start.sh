#!/usr/bin/env bash
set -eo pipefail
umask 002
A=work_dirs/e2e/navsim_v4l_navcart/auto
test -d "$A"
case "$1" in
  cpu) export CUDA_VISIBLE_DEVICES=''; py=/usr/bin/python3;;
  main)
    source env/cuda5090-env.sh
    py="$VIRTUAL_ENV/bin/python"
    if [[ -f $A/STOP ]]; then mv "$A/STOP" "$A/STOP.previous"; fi
    if [[ ! -f $A/adopted.json ]] && flock -n "$A/watch.lock" true; then
        if [[ -f $A/watch_error.json ]]; then mv "$A/watch_error.json" "$A/watch_error.previous"; fi
        nohup setsid "$py" -Bu -m env.e2e.navcart.watch >>"$A/watch.log" 2>&1 </dev/null &
    fi;;
  *) exit 2;;
esac
if flock -n "$A/$1.lock" true; then
    log=$1
    if [[ $1 == main ]]; then log=pipeline; fi
    nohup setsid "$py" -Bu -m env.e2e.navcart.pipeline "$1" >>"$A/$log.log" 2>&1 </dev/null &
    echo "started $1 $!"
else
    echo "$1 already active"
fi
