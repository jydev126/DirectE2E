#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' DIRECTE2E_PHYSICAL_PPU_GUARD=4,5,6,7
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
if [[ $1 != val ]]; then
    export NAVSIM_EXP_ROOT="$PWD/eval_results/e2e/navsim_navhard_two_stage"
    export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_EXP_ROOT:$PYTHONPATH"
fi
export PYTHONPATH="$PYTHONPATH:$PWD/.venv/lib/python3.12/site-packages:/opt/ac2/lib/python3.12/site-packages"
exec python -BSu -m env.evaluation.research_traffic
