#!/usr/bin/env bash
# Run via bash env/alpasim.sh bash env/alpasim/bootstrap.sh
set -euo pipefail
cd "$ALPASIM_RUNTIME"
[[ -z $CUDA_VISIBLE_DEVICES && $VIRTUAL_ENV == "$PWD/venv" ]]
[[ $(git -C src rev-parse HEAD) == c11c5f4b6255e8c5686ee70ae9fb2efdfe8c8280 ]]
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=3 UV_CONCURRENT_BUILDS=2
if ! command -v cargo >/dev/null; then
    url=https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
    (cd tmp
     curl -fsSL --retry 2 "$url" -o rustup-init
     curl -fsSL --retry 2 "$url.sha256" | sha256sum -c -
     chmod +x rustup-init
     ./rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.90.0)
fi
cargo --version
# Linux x86_64 PyPI torch 2.8.0 pins CUDA 12.8. Check the installed build before proceeding.
uv pip install --python "$VIRTUAL_ENV/bin/python" 'torch==2.8.0' 'torchvision==0.23.0'
python -c "import torch; assert torch.version.cuda == '12.8' and not torch.cuda.is_initialized(); print(torch.__version__)"
uv pip install --python "$VIRTUAL_ENV/bin/python" 'torch==2.8.0' 'numpy>=2,<2.3' 'gsplat==1.5.3' pyquaternion ninja 'setuptools<82' \
  ./src/src/{grpc,plugins,utils_rs,utils,eval,trajdata,runtime,controller} ./src/plugins/mtgs
uv pip check --python "$VIRTUAL_ENV/bin/python"
