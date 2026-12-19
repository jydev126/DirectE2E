#!/usr/bin/env bash
# Overlay for the two mainline gRPC servers only. Keep the challenge protos isolated.
set -euo pipefail
cd "$ALPASIM_RUNTIME/services"
[[ -z $CUDA_VISIBLE_DEVICES && $(cat COMMIT) == 8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d ]]
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=180 UV_CONCURRENT_BUILDS=2
uv pip install --target "$PWD/site" --no-deps --no-sources ./src/{grpc,controller,trafficsim,utils_rs}
uv pip install --target "$PWD/site" --no-deps --only-binary :all: --no-index \
    --find-links 'https://data.pyg.org/whl/torch-2.8.0+cu128.html' torch-scatter torch-cluster torch-sparse
mkdir -p bridge
ln -sfn ../site/utils_rs bridge/utils_rs
