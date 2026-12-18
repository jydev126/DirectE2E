#!/usr/bin/env bash
# Server-side CPU entry. Skip the vendor sitecustomize that eagerly imports torch.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
if [[ ! ${BASH_SOURCE[0]} -ef /ada/yjy/DirectE2E/env/evaluation/research.sh ]]; then
    port=${EVALUATION_PORT:-18761}
    [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port<=65535)) || exit 2
    cmd="cd /ada/yjy/DirectE2E && EVALUATION_PORT=$port bash env/evaluation/research.sh"
    for arg in "$@"; do
        printf -v cmd '%s %q' "$cmd" "$arg"
    done
    if [[ " $* " == *" --open "* ]]; then
        bash env/evaluation/start_evaluation.sh >&2
        url=$(ssh -o BatchMode=yes ppu "$cmd")
        printf '%s\n' "$url"
        if [[ $url == "http://127.0.0.1:$port/research?"* && ${REPLAY_OPEN:-1} == 1 ]] && command -v xdg-open >/dev/null; then
            xdg-open "$url" >/dev/null 2>&1 || true
        fi
    else
        exec ssh -o BatchMode=yes ppu "$cmd"
    fi
    exit
fi
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' DIRECTE2E_PHYSICAL_PPU_GUARD=4,5,6,7
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
export PYTHONPATH="$PYTHONPATH:$PWD/.venv/lib/python3.12/site-packages:/opt/ac2/lib/python3.12/site-packages"
exec python -BSu -m env.evaluation.research "$@"
