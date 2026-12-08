#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES=4,5,6,7
_guard="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so"
if [[ ! -f "$_guard" || env/navsim/device_guard.c -nt "$_guard" ]]; then
    cc -shared -fPIC -O2 env/navsim/device_guard.c -ldl -o "${_guard}.tmp"
    mv "${_guard}.tmp" "$_guard"
fi
export LD_PRELOAD="$_guard${LD_PRELOAD:+:$LD_PRELOAD}"
export DIRECTE2E_PHYSICAL_PPU_GUARD=4,5,6,7
exec python "$@"
