#!/usr/bin/env bash
# Source and venv layout for a clean checkout on 5090. Never modify an existing checkout.
set -euo pipefail
umask 002
cd "$(dirname "$0")/../.."
test "$PWD" = /ada/yjy/DirectE2E
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
r=$PWD/work_dirs/alpasim_runtime
export HOME=$r/cache/home TMPDIR=$r/tmp XDG_CACHE_HOME=$r/cache UV_CACHE_DIR=$r/cache/uv
export UV_PYTHON_INSTALL_DIR=$r/cache/python GIT_LFS_SKIP_SMUDGE=1
export PATH=/ada/yjy/.local/bin:/usr/bin:/bin
mkdir -p "$HOME" "$TMPDIR"
cd "$r"
challenge=c11c5f4b6255e8c5686ee70ae9fb2efdfe8c8280
main=8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d
if [[ ! -e src ]]; then
    git clone --no-checkout --depth=1 https://github.com/NVlabs/alpasim.git src
    git -C src fetch --depth=1 origin "$challenge"
    git -C src checkout --detach "$challenge"
fi
test "$(git -C src rev-parse HEAD)" = "$challenge"
if [[ ! -e services ]]; then
    git -C src cat-file -e "$main^{commit}" || git -C src fetch --depth=1 origin "$main"
    mkdir services
    git -C src archive "$main" src/{controller,grpc,plugins,runtime,utils,utils_rs,trafficsim} \
        src/wizard/configs/{controller,trafficsim} data/trafficsim-models | tar xf - -C services
    echo "$main" > services/COMMIT
fi
test "$(cat services/COMMIT)" = "$main"
if [[ ! -e venv ]]; then
    uv venv --python /usr/bin/python3 --no-project "$r/venv"
fi
