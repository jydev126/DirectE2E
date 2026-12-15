"""CPU-only TensorBoard service; public entry point: bash env/e2e/tensorboard.sh."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
RUNTIME = ROOT / "work_dirs/tensorboard"
RUNS = RUNTIME / "runs"
PORT = 6006
URL = f"http://127.0.0.1:{PORT}"
# These contain dependencies or dataset/metric caches, never training outputs.
SKIP = {ROOT / "work_dirs" / path for path in (
    "ppu_runtime", "navsim_runtime", "tensorboard", "navsim/metric_cache",
    "navsim/metric_cache_navtrain", "navsim/epdms_navtest/metric_cache", "navsim/v2a/cache",
    "v5a_runtime", "e2e/navsim_v5a_ego3d/eight_cam/cache",
    "e2e/navsim_depth_scorer/metric_cache_val", "e2e/navsim_depth_scorer/metric_cache_smoke",
)}


def refresh_runs():
    """Index event files only, so TB does not walk millions of cached data files."""
    RUNS.mkdir(parents=True, exist_ok=True)
    wanted = set()
    for directory, dirs, files in os.walk(ROOT / "work_dirs"):
        base = Path(directory)
        dirs[:] = sorted(d for d in dirs if base / d not in SKIP)
        for name in files:
            if "tfevents" not in name:
                continue
            source = base / name
            link = RUNS / source.relative_to(ROOT / "work_dirs")
            wanted.add(link)
            if not link.is_symlink():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(source)
    for link in RUNS.rglob("*"):
        if link.is_symlink() and link not in wanted:
            link.unlink()
    return len(wanted)


def watch_runs():
    while True:
        time.sleep(30)
        try:
            refresh_runs()
        except OSError as error:
            print(f"事件目录刷新失败：{error}", file=sys.stderr, flush=True)


def configure():
    # Keep caches and temporary files inside the project, including TB's info file.
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none",
                      TMPDIR=str(RUNTIME / "tmp"), XDG_CACHE_HOME=str(ROOT / ".cache"),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    (RUNTIME / "tmp").mkdir(parents=True, exist_ok=True)
    # Resolve venv packages without site initialization (Python 3.12 -S resets prefix).
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for base in (ROOT / ".venv", Path(sys.executable).parent.parent, Path(sys.base_prefix)):
        packages = str(base / "lib" / version / "site-packages")
        if packages not in sys.path:
            sys.path.append(packages)
    import tensorboard.compat
    from tensorboard.compat import tensorflow_stub
    tensorboard.compat.tf = tensorflow_stub
    from tensorboard import default, program
    server = program.TensorBoard(plugins=default.get_plugins())
    server.configure(argv=[
        "tensorboard", "--logdir", str(RUNS),
        "--host", "127.0.0.1", "--port", str(PORT), "--load_fast=false",
        "--reload_interval", "30", "--samples_per_plugin", "scalars=1000000",
    ])
    return server


def option(args, name, default=None):
    for i, arg in enumerate(args):
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
        if arg == name and i + 1 < len(args):
            return args[i + 1]
    return default


def identity(pid):
    """Use start time as well as PID; an exited process may leave a zombie."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def old_servers():
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = proc.joinpath("cmdline").read_bytes().decode().split("\0")[:-1]
            own = str(SCRIPT) in args[:4] and "--serve" in args
            legacy = any(Path(a).name == "tensorboard" or a == "tensorboard.main"
                         for a in args[:4])
            if not own:
                if not legacy or option(args, "--port", "6006") != "6006":
                    continue
                logdir = option(args, "--logdir")
                spec = option(args, "--logdir_spec")
                paths = [logdir] if logdir else [p.split(":", 1)[-1] for p in (spec or "").split(",") if p]
                cwd = proc.joinpath("cwd").resolve()
                if not paths or not all((cwd / p).resolve().is_relative_to(ROOT) for p in paths):
                    continue
            pid = int(proc.name)
            stamp = identity(pid)
            if stamp is not None:
                yield pid, stamp
        except (OSError, UnicodeError):
            continue


def stop_old():
    old = list(old_servers())
    for pid, stamp in old:
        if identity(pid) == stamp:
            print(f"停止旧 TensorBoard：PID {pid}", flush=True)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(identity(pid) == stamp for pid, stamp in old):
        time.sleep(0.2)
    for pid, stamp in old:
        if identity(pid) == stamp:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and any(identity(pid) == stamp for pid, stamp in old):
        time.sleep(0.1)
    # Never kill unrelated services to free the fixed port.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", PORT))
        except OSError as error:
            raise RuntimeError("6006 仍被占用；未停止其它项目或非 TensorBoard 进程。") from error


def restart():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / "restart.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        configure()  # Validate dependencies and flags before stopping a working server.
        stop_old()
        pidfile = RUNTIME / "tensorboard.pid"
        pidfile.unlink(missing_ok=True)
        logfile = RUNTIME / "tensorboard.log"
        with logfile.open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-S", str(SCRIPT), "--serve"], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        pidfile.write_text(f"{child.pid}\n")
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(120):
            if child.poll() is not None:
                break
            try:
                with http.open(URL + "/data/plugin/scalars/tags", timeout=1) as response:
                    if response.status == 200 and any(json.load(response).values()):
                        print(f"TensorBoard 已后台启动：{URL}（PID {child.pid}）")
                        print(f"全部训练日志：{ROOT / 'work_dirs'}")
                        print(f"服务日志：{logfile}")
                        print("远程查看：ssh -p 201 -N -L 6006:127.0.0.1:6006 yjy@8.130.170.205")
                        return
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.5)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        pidfile.unlink(missing_ok=True)
        raise RuntimeError(f"TensorBoard 启动失败；请查看 {logfile}")


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--serve"]:
            print(f"已汇总 {refresh_runs()} 个事件文件", flush=True)
            threading.Thread(target=watch_runs, daemon=True).start()
            sys.exit(configure().main())
        elif sys.argv[1:] in (["--help"], ["-h"]):
            print("用法：bash env/e2e/tensorboard.sh\n固定 6006，默认重启并后台读取全部 work_dirs；不接受端口覆盖。")
        elif sys.argv[1:]:
            raise RuntimeError("不支持此参数；运行 --help 查看用法。")
        else:
            restart()
    except (RuntimeError, ImportError) as error:
        sys.exit(str(error))
