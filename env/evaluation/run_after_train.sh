#!/usr/bin/env bash
# Wait for the selected training run, then evaluate explicit checkpoints.
set -euo pipefail
if [[ $# -lt 2 || "$1" != --run-dir ]]; then
  echo 'Usage: run_after_train.sh --run-dir RUN --config CONFIG --checkpoints CKPT... --out OUT [evaluation options]' >&2
  exit 2
fi
run="$(realpath "$2")"
shift 2
source "$(dirname "${BASH_SOURCE[0]}")/../ppu-env.sh"
test -f "$run/launch.lock"
exec 9<"$run/launch.lock"
flock -s 9
python - "$run" <<'CHECK'
import json, sys
from pathlib import Path
attempts=sorted(Path(sys.argv[1]).glob('attempt_*'))
assert attempts, 'No completed training attempt'
assert json.loads((attempts[-1]/'exit_status.json').read_text())['exit_code']==0
CHECK
exec python "$DIRECTE2E_ROOT/env/evaluation/val_curve.py" "$@"
