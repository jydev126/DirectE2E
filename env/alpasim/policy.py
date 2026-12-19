"""Config + checkpoint driven EMA inference worker in .venv-5090 over a private socketpair."""

import io
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


def send(sock, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    sock.sendall(struct.pack("!I", buf.tell()))
    sock.sendall(buf.getbuffer())


def receive(sock):
    def read(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("Disconnected policy worker")
            buf.extend(chunk)
        return buf

    (size,) = struct.unpack("!I", read(4))
    if not 0 < size < 64 << 20:
        raise ValueError(size)
    with np.load(io.BytesIO(read(size)), allow_pickle=False) as data:
        return dict(data)


class PolicyWorker:
    """Spawn a read-only model inference subprocess in .venv-5090 for any DirectE2E config+ckpt."""

    def __init__(self, config_path, ckpt_path, *, use_ema=True):
        root = Path.cwd()
        self.config_path = str(Path(config_path))
        self.ckpt_path = str(Path(ckpt_path))
        self.cfg = json.loads(Path(self.config_path).read_text())
        native = root / "work_dirs/cuda5090/v4"
        devkit = root / "work_dirs/navsim_runtime"
        venv = root / ".venv-5090"
        env = dict(
            os.environ,
            VIRTUAL_ENV=str(venv),
            NAVSIM_DEVKIT_ROOT=str(devkit / "navsim"),
            OPENSCENE_DATA_ROOT="/dataset/yjy/navsim",
            NUPLAN_MAPS_ROOT=str(root / "work_dirs/simscale_check/maps"),
            PYTHONPATH=os.pathsep.join(
                map(
                    str,
                    [
                        native / "native",
                        native / "devkit",
                        native / "packages",
                        root,
                        devkit / "navsim",
                        devkit / "nuplan",
                    ],
                )
            ),
        )
        env["PATH"] = str(venv / "bin") + ":/usr/bin:/bin"
        env.pop("CUDA_HOME", None)
        self.sock, child = socket.socketpair()
        self.sock.settimeout(600)
        cmd = [
            str(venv / "bin/python"),
            "-P",
            "-u",
            "-m",
            "env.alpasim.policy",
            str(child.fileno()),
            self.config_path,
            self.ckpt_path,
            "1" if use_ema else "0",
        ]
        with child:
            self.worker = subprocess.Popen(cmd, env=env, pass_fds=[child.fileno()])
        try:
            ready = receive(self.sock)
            self.epoch = int(ready["epoch"].item())
        except BaseException:
            self.close()
            raise

    def __call__(self, features):
        send(self.sock, **features)
        return receive(self.sock)["plan"]

    def close(self):
        try:
            self.sock.close()
        finally:
            self.worker.wait(timeout=30)


def _build_and_load(cfg, ckpt_path, use_ema):
    import torch

    from env.e2e.v4_runtime import sha

    path = Path(ckpt_path)
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    arch = cfg.get("arch_version", "v4")
    if arch == "v4l":
        from env.e2e.v4l_runtime import build_model

        net = build_model(cfg, load_pretrained=False)
    else:
        from env.e2e.v4_runtime import build

        net = build(cfg, next(Path("ckpts").glob("cascade*.pth")))
    key = "ema" if (use_ema and "ema" in ck) else "model"
    net.load_state_dict(ck[key], strict=True)
    epoch = int(ck.get("epoch", -1))
    ema_updates = int(ck.get("ema_updates", -1))
    del ck
    return net, epoch, ema_updates, key, sha(path)


def worker(sock, config_path, ckpt_path, use_ema):
    import torch

    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling

    torch.set_num_threads(2)
    torch.manual_seed(0)
    cfg = json.loads(Path(config_path).read_text())
    arch = cfg.get("arch_version", "v4")
    net, epoch, ema_updates, key, digest = _build_and_load(cfg, ckpt_path, use_ema)
    device = "cpu"
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        if not os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") or torch.cuda.device_count() != 1:
            raise ValueError("Need one explicitly selected card")
        device = "cuda:0"
    use_amp = bool(arch == "v4l" and cfg.get("amp_bf16", False) and device == "cuda:0")
    net.eval().requires_grad_(False).to(device)
    print(
        f"Policy[{arch}] {ckpt_path} sha={digest[:12]} key={key} epoch={epoch} "
        f"ema_updates={ema_updates} device={device} amp_bf16={use_amp}",
        flush=True,
    )
    send(sock, epoch=epoch)
    with torch.inference_mode(), DeterministicSampling():
        while True:
            try:
                fields = receive(sock)
            except EOFError:
                return
            x = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in fields.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = net(x, return_details=True)
            plan = pred["poses"][0].float().cpu().numpy()
            if (
                plan.shape != (8, 3)
                or not np.isfinite(plan).all()
                or not torch.equal(pred["selected"], pred["score"].argmax(1))
            ):
                raise ValueError("Invalid policy selection")
            send(sock, plan=plan)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: python -m env.alpasim.policy <fd> <config> <ckpt> <use_ema:0|1>")
    fd, config_path, ckpt_path, use_ema = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
    with socket.socket(fileno=fd) as sock:
        worker(sock, config_path, ckpt_path, use_ema)
