#!/usr/bin/env bash
# Show every TensorBoard run below work_dirs; restart the project service on 6006.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${TENSORBOARD_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi
# -S skips the vendor sitecustomize that imports Torch. Dependencies are added
# explicitly by the helper, without executing sitecustomize or .pth files.
exec "$python_bin" -S "$root/env/e2e/tensorboard_server.py" "$@"
