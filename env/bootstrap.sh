#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/ppu-env.sh"
cd "$DIRECTE2E_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python /opt/ac2/bin/python --system-site-packages --no-python-downloads .venv
fi
python - <<'PY'
from pathlib import Path
import sys, torch
assert Path(sys.prefix).resolve() == (Path.cwd() / '.venv').resolve(), sys.prefix
assert torch.__version__ == '2.9.0+ali.10.ppu2.1.0.cu130', torch.__version__
assert str(Path(torch.__file__).resolve()).startswith('/opt/ac2/'), torch.__file__
print('Python:', sys.version)
print('Vendor Torch:', torch.__version__, torch.__file__)
print('PPU count:', torch.cuda.device_count())
assert torch.cuda.device_count() > 0
PY
