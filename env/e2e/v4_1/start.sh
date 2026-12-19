#!/usr/bin/env bash
set -eo pipefail
umask 002
cd "$(dirname "$0")/../../.."
Q=work_dirs/e2e/navsim_v4.1_kinematic/queue
mkdir -p "$Q"
if (( $# == 0 )); then set -- 0 1; fi
for id in "$@"; do
    [[ $id =~ ^[01]$ ]]
    if ! flock -n "$Q/worker$id.lock" true; then
        echo "Partition $id is already running" >&2
        continue
    fi
    nohup setsid bash env/e2e/v4_1/run.sh cpu -m env.e2e.v4_1.queue "$id" </dev/null >>"$Q/worker$id.log" 2>&1 &
    echo "$!" >"$Q/worker$id.pid"
done
