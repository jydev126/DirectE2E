#!/usr/bin/env bash
# Recreate only project-local runtime dependencies, preserving vendor Torch and SDK.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
runtime="$root/work_dirs/ppu_runtime"
mkdir -p "$runtime/archives" "$runtime/sources" "$root/tmp"
test -d /ada/yjy/ppu-sdk/CUDA_SDK/lib64
test -x .venv/bin/python
gcc -O2 -shared -fPIC env/ppu_write_guard.c -o "$runtime/ppu_write_guard.so" -ldl
source env/ppu-env.sh
python -c 'import torch; assert torch.__version__ == "2.9.0+ali.10.ppu2.1.0.cu130"; assert torch.cuda.device_count() > 0'
source_archive() {
    local repo="$1" tag="$2" dest="$3" hash="$4" archive
    archive="$runtime/archives/$dest.tar.gz"
    if [[ ! -f "$archive" ]]; then
        curl -fL --retry 3 "https://codeload.github.com/open-mmlab/$repo/tar.gz/refs/tags/$tag" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    echo "$hash  $archive" | sha256sum -c -
    if [[ ! -d "$runtime/sources/$dest" ]]; then
        mkdir -p "$runtime/sources/$dest"
        tar -xf "$archive" --strip-components=1 -C "$runtime/sources/$dest"
    fi
}
source_archive mmcv v1.6.1 mmcv-1.6.1 784345bd82b6638b9e8a2c684bcddf74e2b9fd44f43ad21b3b573bd6ae5929bb
source_archive mmdetection v2.26.0 mmdetection-v2.26.0 eb1ff15e4534ec08aaf040683b475885b9ca153e32263d79b0adeb1c13731f46
source_archive mmsegmentation v0.29.1 mmsegmentation-v0.29.1 5acebef362b1c4fb483f0e665b3d0d276ab1932d58e686c265cd357593ffb304
source_archive mmclassification v0.25.0 mmclassification-0.25.0 8f1173a2c8d6155adb214c7d228b0c9b9f70a0554b39570b11fec5ed85f3d79e
# Shapely 1.8 has no Python 3.12 wheel; its ctypes geometry API works
# with the 3.11 manylinux wheel's bundled GEOS, without the optional speedups.
if [[ ! -d "$runtime/compat-shapely/shapely" ]]; then
    python -m pip --disable-pip-version-check download --no-deps --only-binary=:all: --platform manylinux2014_x86_64 --python-version 311 --abi cp311 --dest "$runtime/archives" Shapely==1.8.5.post1
    python - "$runtime" <<'PY'
from pathlib import Path
import sys, zipfile
runtime = Path(sys.argv[1])
wheels = list((runtime / "archives").glob("[Ss]hapely-1.8.5.post1-*.whl"))
assert len(wheels) == 1, wheels
with zipfile.ZipFile(wheels[0]) as z:
    z.extractall(runtime / "compat-shapely")
PY
fi
python -c 'import shapely; from shapely.geometry import Point; print(shapely.__version__, Point(1,2).buffer(1).area)'
if ! command -v ninja >/dev/null; then
    if [[ ! -x "$runtime/tools/ninja/data/bin/ninja" ]]; then
        python -m pip --disable-pip-version-check install --no-deps --only-binary=:all: --target "$runtime/tools" ninja==1.11.1.4
    fi
    export PATH="$runtime/tools/ninja/data/bin:$PATH"
fi
ninja --version
cd "$runtime/sources/mmcv-1.6.1"
if patch -p1 --dry-run -R < "$root/env/mmcv-1.6.1-torch29.patch" >/dev/null 2>&1; then
    echo 'MMCV patch already applied'
else
    patch -p1 --dry-run < "$root/env/mmcv-1.6.1-torch29.patch"
    patch -p1 < "$root/env/mmcv-1.6.1-torch29.patch"
fi
MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-8}" python setup.py build_ext --inplace
cd "$root"
python env/preflight.py --config configs/bev_next/bev_planner.py
python env/verify_bevplanner.py --config configs/bev_next/bev_planner.py
python env/verify_data.py
