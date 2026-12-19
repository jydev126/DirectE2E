"""Read-only EMA inference in the existing 5090 environment over a private socketpair."""

import io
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
                raise EOFError("Disconnected EMA worker")
            buf.extend(chunk)
        return buf

    (size,) = struct.unpack("!I", read(4))
    if not 0 < size < 32 << 20:
        raise ValueError(size)
    with np.load(io.BytesIO(read(size)), allow_pickle=False) as data:
        return dict(data)


class V4:
    def __init__(self):
        root = Path.cwd()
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
        with child:
            self.worker = subprocess.Popen(
                [venv / "bin/python", "-P", "-u", "-m", "env.alpasim.v4", str(child.fileno())],
                env=env,
                pass_fds=[child.fileno()],
            )
        try:
            assert receive(self.sock)["epoch"].item() == 8
        except BaseException:
            self.close()
            raise

    def __call__(self, features):
        send(self.sock, **features)
        return receive(self.sock)["plan"]

    def close(self):
        self.sock.close()
        self.worker.wait(timeout=30)


def worker(sock):
    import torch

    from env.e2e.v4_runtime import DeterministicSampling, build, read, sha
    from env.navsim.visual_config import validate_visual_checkpoint

    torch.set_num_threads(2)
    torch.manual_seed(0)
    cfg = read("configs/e2e/navsim_v4_kinematic.json")
    path = Path(cfg["work_dir"]) / "train/epoch_8.pth"
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    validate_visual_checkpoint(ck)
    if ck["epoch"] != 8 or ck["ema_updates"] != 21280 or ck["config"] != cfg:
        raise ValueError("Unexpected checkpoint")
    net = build(cfg, next(Path("ckpts").glob("cascade*.pth")))
    net.load_state_dict(ck["ema"], strict=True)
    del ck
    device = "cpu"
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        if not os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") or torch.cuda.device_count() != 1:
            raise ValueError("Need one explicitly selected card")
        device = "cuda:0"
    net.eval().requires_grad_(False).to(device)
    print("V4 EMA", path, sha(path), "epoch=8 updates=21280 strict=True", device, flush=True)
    send(sock, epoch=8)
    with torch.inference_mode(), DeterministicSampling():
        while True:
            try:
                fields = receive(sock)
            except EOFError:
                return
            test = fields.pop("_verify_input", None)
            x = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in fields.items()}
            if test is not None:
                assert device == "cpu"
                from .check_input import verify

                verify(net, cfg, x)
            pred = net(x, return_details=True)
            plan = pred["poses"][0].cpu().numpy()
            if (
                plan.shape != (8, 3)
                or not np.isfinite(plan).all()
                or not torch.equal(pred["selected"], pred["score"].argmax(1))
            ):
                raise ValueError("Invalid V4 selection")
            send(sock, plan=plan)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with socket.socket(fileno=int(sys.argv[1])) as sock:
            worker(sock)
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise ValueError("CPU check only")
        policy = V4()
        try:
            from .check_input import sample
            from .driver import v4_features

            features = v4_features(*sample())
            features["_verify_input"] = np.array(True)
            print("PASS CPU RGB fixture, EMA output", policy(features).shape)
        finally:
            policy.close()
