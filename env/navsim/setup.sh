#!/usr/bin/env bash
# Prepare a project-local NAVSIM overlay on the existing PPU stack.
set -eo pipefail
cd "$(dirname "$0")/../.."
source env/navsim-env.sh
mkdir -p "$NAVSIM_RUNTIME/archives"
source_archive() {
    local repo="$1" version="$2" checksum="$3" dest="$4"
    local archive="$NAVSIM_RUNTIME/archives/$dest-${version##*/}.tar.gz"
    if [[ ! -f "$archive" ]]; then
        curl -fL --retry 3 "https://codeload.github.com/$repo/tar.gz/$version" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    echo "$checksum  $archive" | sha256sum -c -
    mkdir -p "$NAVSIM_RUNTIME/$dest"
    tar -xf "$archive" --strip-components=1 -C "$NAVSIM_RUNTIME/$dest"
}
source_archive autonomousvision/navsim 3e8291bfa89ff247231e0227778840cd0a036896 \
    100a61634bf4690904a23c1f418225917693f1b61042ad95de7c78bc08f956e9 navsim
source_archive motional/nuplan-devkit refs/tags/nuplan-devkit-v1.2 \
    c1d42c3fb25fc51e1693827e44f55e30008ec87ad703a027e56810917e0eb074 nuplan
uv pip install --python "$DIRECTE2E_ROOT/.venv/bin/python" --target "$NAVSIM_RUNTIME/packages" \
    --no-deps -r env/navsim/requirements-ppu.txt
python -m env.navsim.prepare_runtime
