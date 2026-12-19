#!/usr/bin/env bash
set -euo pipefail
[[ -z $CUDA_VISIBLE_DEVICES ]]
uv pip check --python "$VIRTUAL_ENV/bin/python"
for mode in challenge services; do
    bash env/alpasim/mode.sh "$mode" -m env.alpasim.check "$mode"
done
bash env/alpasim/mode.sh challenge -m env.alpasim.test_driver
