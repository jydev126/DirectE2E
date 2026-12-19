#!/usr/bin/env bash
set -euo pipefail
cd "$ALPASIM_RUNTIME"
[[ -z $CUDA_VISIBLE_DEVICES && $VIRTUAL_ENV == "$PWD/venv" ]]
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=3
uv pip install --python "$VIRTUAL_ENV/bin/python" 'torch==2.8.0' 'numpy>=2,<2.3' 'osqp>=1.0.4' 'casadi<3.8' \
    torch-geometric loguru hydra-core onnx==1.17.0 protobuf==4.25.9
uv pip check --python "$VIRTUAL_ENV/bin/python"
uv pip freeze --python "$VIRTUAL_ENV/bin/python" > requirements.txt
