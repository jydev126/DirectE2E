"""Verify both import graphs independently and pin the concrete deployed packages."""

import importlib
import os
import sys
from importlib.metadata import version

import torch
from alpasim_grpc import API_VERSION_MESSAGE

if os.environ["CUDA_VISIBLE_DEVICES"]:
    raise ValueError("CPU preflight only")
groups = dict(
    challenge=[
        "alpasim_runtime.event_loop",
        "alpasim_runtime.simulate.__main__",
        "alpasim_grpc.v0.egodriver_pb2_grpc",
        "alpasim_mtgs.server.main",
        "gsplat.rendering",
        "env.alpasim.rollout",
    ],
    services=[
        "alpasim_controller.mpc_impl.sqp_mpc",
        "alpasim_trafficsim.grpc.catk_trafficsim",
        "torch_cluster",
        "torch_sparse",
        "torch_scatter",
        "env.alpasim.services",
    ],
)
mode = sys.argv[1]
for name in groups[mode]:
    mod = importlib.import_module(name)
    print(name, mod.__file__)
for pkg in [
    "torch",
    "numpy",
    "gsplat",
    "grpcio",
    "alpasim-grpc",
    "alpasim-controller",
    "alpasim-runtime",
    "alpasim-mtgs",
    "trajdata-alpasim",
    "osqp",
    "torch-geometric",
    "protobuf",
]:
    print(pkg, version(pkg))
if mode == "challenge":
    from .client import configs

    sim, evaluation = configs()
    print(sim.control_timestep_us, sim.force_gt_duration_us, evaluation.enabled)
else:
    from .services import config

    print(config())
    assert config().mpc_implementation == "sqp"
assert version("alpasim-grpc") == ("0.54.0" if mode == "challenge" else "0.57.0")
assert not torch.cuda.is_initialized()
print("PASS", mode, API_VERSION_MESSAGE)
