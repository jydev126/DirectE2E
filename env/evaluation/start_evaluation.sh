#!/usr/bin/env bash
# From a workstation, start the private server if necessary and forward it over SSH.
set -euo pipefail
root=/ada/yjy/DirectE2E
runtime="$root/work_dirs/val_replay/runtime"
sock="$runtime/http.sock"

die() { echo "$*" >&2; exit 1; }

# -I -S avoids vendor sitecustomize and Torch even on the server.
catalog_ready() {
    curl -q --noproxy '*' -fs --max-time 15 "$@" |
        python3 -ISc '
import json, sys
try:
    c = json.load(sys.stdin)
    m = c["model_datasets"]
    ok = (c.get("research")==1 and m.get("navsim_v4_kinematic.json") == "NAVSIM"
          and m.get("nuscenes_base.json") == "nuScenes"
          and list(m.values()).count("NAVSIM") >= 6 and len(c["navsim_logs"]) == 214)
except (ValueError, KeyError, TypeError, AttributeError):
    ok = False
sys.exit(0 if ok else 1)'
}

start_server() {
    cd "$root"
    umask 077
    mkdir -p "$runtime"
    exec 9>"$runtime/start.lock"
    flock -w 90 9 || die "回放服务启动锁超时"
    local log="$runtime/service.log" pid
    local probe=(--unix-socket "$sock" http://localhost/api/catalog)
    if [[ -S "$sock" ]] && catalog_ready "${probe[@]}"; then
        echo "已复用服务器上的 Evaluation 服务"
        return
    fi

    # Only remove our own stale socket on ECONNREFUSED. Never stop a process.
    python3 -IS - "$sock" <<'PYTHON'
import os, socket, stat, sys
from pathlib import Path
p = Path(sys.argv[1])
if os.path.lexists(p):
    info = p.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        sys.exit(f"无法安全复用 {p}，已保留原文件")
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(3)
        try:
            s.connect(str(p))
        except ConnectionRefusedError:
            if not os.path.samestat(info, p.lstat()):
                sys.exit("回放套接字正在变化，请重试")
            p.unlink()
        else:
            sys.exit("现有服务仍在监听，但模型目录检查失败，未替换服务")
PYTHON
    source env/navsim-env.sh
    export PYTHONPATH="$PYTHONPATH:$root/.venv/lib/python3.12/site-packages:/opt/ac2/lib/python3.12/site-packages"
    export CUDA_VISIBLE_DEVICES="" DIRECTE2E_PHYSICAL_PPU_GUARD="4,5,6,7"
    local guard="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so"
    [[ -r "$guard" && -r "$LD_PRELOAD" ]] || die "缺少项目设备或写入保护库"
    export LD_PRELOAD="$guard:$LD_PRELOAD"
    nohup setsid "$root/.venv/bin/python" -BS -m env.evaluation.val_replay_server --devices 6,7 \
        --socket "$sock" --out eval_results/val_replay \
        --e2e-cache work_dirs/e2e/nuscenes_cache \
        --navsim-manifest work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/val_manifest.json \
        --navsim-cache work_dirs/navsim/v2a/cache \
        --model configs/e2e/nuscenes_base.json work_dirs/e2e/nuscenes_base_train_v3_depth_filter \
        --model configs/e2e/nuscenes_base.json work_dirs/e2e/nuscenes_base_train_v2 \
        --model configs/e2e/nuscenes_gtrs_scorer.json work_dirs/e2e/nuscenes_gtrs_scorer_train \
        --model configs/bev_next/bev_planner_fb_mmp.py work_dirs/fb_mmp/step5_fixed/train \
        --model configs/bev_next/bev_planner.py work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908 \
        --model configs/bev_next/bev_planner_ego_query.py work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118 \
        --model configs/e2e/navsim_v4_kinematic.json work_dirs/e2e/navsim_v4_kinematic/train \
        --model configs/e2e/navsim_v3_potential.json work_dirs/e2e/navsim_v3_potential/train \
        --model configs/e2e/navsim_depth_listwise_scorer.json work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train \
        --model configs/e2e/navsim_depth.json work_dirs/e2e/navsim_depth_train \
        --model configs/e2e/navsim_base.json work_dirs/e2e/navsim_base_train \
        --model configs/navsim/bev_planner_v2a.json work_dirs/navsim/v2a/full_train \
        --preferred-weight navsim_v4_kinematic.json 'epoch_8.pth#ema' \
        --preferred-weight navsim_v3_potential.json 'epoch_8.pth#ema' \
        --preferred-weight navsim_depth_listwise_scorer.json 'best_ema.pth#ema' \
        9>&- </dev/null >>"$log" 2>&1 &
    pid=$!
    local deadline=$((SECONDS + 90))
    while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
        if [[ -S "$sock" ]] && catalog_ready "${probe[@]}"; then
            echo "$pid" >"$runtime/service.pid"
            echo "Evaluation 服务已就绪，PID $pid"
            return
        fi
        sleep 1
    done
    die "回放服务未就绪，请查看 $log"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "用法  bash start_evaluation.sh [--server]"
    echo "本机自动建立 SSH 转发，可用 EVALUATION_PORT 指定本地端口。--server 仅启动服务器端。"
    exit 0
fi
[[ $# == 0 || ( $# == 1 && $1 == --server ) ]] || die "运行 bash start_evaluation.sh --help 查看用法"
if [[ ${1:-} == --server || ${BASH_SOURCE[0]} -ef "$root/env/evaluation/start_evaluation.sh" ]]; then
    start_server
    exit 0
fi

port=${EVALUATION_PORT:-18761}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || die "本地端口无效"
url="http://127.0.0.1:$port/"
if ! catalog_ready "${url}api/catalog"; then
    ssh_opts=(-p 201 -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
    host=yjy@8.130.170.205
    # The local copy can be run on its own, even before this file is deployed.
    ssh "${ssh_opts[@]}" "$host" 'bash -s -- --server' < "${BASH_SOURCE[0]}"
    if ! catalog_ready "${url}api/catalog"; then
        ssh "${ssh_opts[@]}" -fNT -o ExitOnForwardFailure=yes -L "127.0.0.1:$port:$sock" "$host" ||
            die "SSH 转发失败，若端口被占用可换用 EVALUATION_PORT=18762"
        catalog_ready "${url}api/catalog" || die "无法通过本地端口读取模型目录，请检查 SSH 转发"
    fi
fi
printf '评测分析  %sresearch\n' "$url"
printf 'NAVSIM    %s?dataset=NAVSIM\nnuScenes  %s\n' "$url" "$url"
