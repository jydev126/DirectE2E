#!/usr/bin/env bash
# Link only raw dataset subdirectories; generated infos stay in DirectE2E.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
test "$root" = /ada/yjy/DirectE2E
mkdir -p "$root/data/nuscenes" "$root/ckpts" "$root/work_dirs" "$root/eval_results"
link_once() {
  local source="$1" dest="$2"
  if [[ -L "$dest" ]]; then
    [[ "$(readlink "$dest")" = "$source" ]] || { echo "Unexpected link: $dest" >&2; return 1; }
  elif [[ -e "$dest" ]]; then
    echo "Will not replace existing path: $dest" >&2; return 1
  else
    ln -s "$source" "$dest"
  fi
}
for name in samples sweeps v1.0-trainval maps can_bus; do
  test -d "/dataset/nuscenes/$name"
  link_once "/dataset/nuscenes/$name" "$root/data/nuscenes/$name"
done
ls -l "$root/data/nuscenes"
