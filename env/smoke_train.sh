#!/usr/bin/env bash
# Compatibility entry point; all experiment choices are explicit CLI arguments.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/ppu-env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
exec python "$DIRECTE2E_ROOT/env/train.py" --smoke "$@"
