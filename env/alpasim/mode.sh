#!/usr/bin/env bash
# Run from env/alpasim.sh. Different generated descriptors must live in separate processes.
set -euo pipefail
s=$ALPASIM_RUNTIME/services
c=$ALPASIM_RUNTIME/src/src
export GIT_HASH=c11c5f4b6255e8c5686ee70ae9fb2efdfe8c8280
case "$1" in
  challenge) export PYTHONPATH="$c/runtime:$c/eval/src:$PWD";;
  bridge) export PYTHONPATH="$s/bridge:$s/src/trafficsim:$c/runtime:$c/eval/src:$PWD";;
  services) export GIT_HASH=8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d PYTHONPATH="$s/src/plugins:$s/src/controller:$s/src/trafficsim:$s/src/runtime:$s/src/utils:$s/site:$PWD";;
  *) exit 2;;
esac
shift
exec python -u "$@"
