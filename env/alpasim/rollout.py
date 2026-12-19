"""One local, non-SLURM MTGS episode. Launch once per explicitly idle device."""

import argparse
import asyncio
import json
import logging
import multiprocessing
import os
import random
import re
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import grpc
import torch
import yaml
from alpasim_grpc.v0 import (
    common_pb2,
    controller_pb2_grpc,
    sensorsim_pb2_grpc,
    traffic_pb2_grpc,
)
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_mtgs.server.servicer import MTGSSensorsimService
from alpasim_runtime import VERSION_MESSAGE
from alpasim_runtime.camera_catalog import CameraCatalog
from alpasim_runtime.event_loop import create_event_rollout
from alpasim_runtime.services.controller_service import ControllerService
from alpasim_runtime.services.driver_service import DriverService
from alpasim_runtime.services.physics_service import PhysicsService

from .assets import HOT, sha
from .client import ExposureSensors, Traffic, services, unbound
from .driver import Driver, constant_speed, make_transform, server
from .evidence import extract
from .scene import PILOT, load


async def rollout(
    scene,
    manifest,
    out,
    policy_name,
    *,
    config_path=None,
    ckpt_path=None,
    use_ema=True,
    allow_missing_assets=False,
    shared_policy=None,
    shared_transform=None,
):
    alignment = Path(os.environ["ALPASIM_RUNTIME"]) / "mtgs_alignment.json"
    if not allow_missing_assets and alignment.exists():
        rows = {row["scene"]: row["alignment"] for row in json.loads(alignment.read_text())}
        if scene in rows and rows[scene]["no_motion_asset"]:
            raise ValueError(f"Missing MTGS motion assets for {scene}: {rows[scene]['no_motion_asset']}")
    if not os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use env/alpasim.sh with one completely idle physical GPU")
    info = json.loads(manifest.read_text())
    assert scene in info["scenes"]
    files = {
        k: v
        for key, part in info.items()
        if key.startswith("part")
        for k, v in part["files"].items()
        if k.startswith("navtest/assets/" + scene + "/")
    }
    if not files or any(sha(HOT / k) != v["sha256"] for k, v in files.items()):
        raise ValueError("Unverified asset set")
    return await run_episode(
        scene,
        manifest,
        out,
        policy_name,
        MTGSSensorsimService,
        config_path=config_path,
        ckpt_path=ckpt_path,
        use_ema=use_ema,
        shared_policy=shared_policy,
        shared_transform=shared_transform,
    )


async def run_episode(
    scene,
    manifest,
    out,
    policy_name,
    sensor_factory,
    *,
    fixture=False,
    config_path=None,
    ckpt_path=None,
    use_ema=True,
    shared_policy=None,
    shared_transform=None,
):
    if fixture and (policy_name != "dummy" or os.environ["CUDA_VISIBLE_DEVICES"]):
        raise ValueError("Test cameras are only available to CPU dummy")
    cv2.setNumThreads(1)
    random.seed(0)
    torch.manual_seed(0)
    data = load(scene, manifest)
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        run_name=out.name,
        run_uuid=str(uuid.uuid4()),
        scene=scene,
        policy=policy_name,
        config=str(config_path) if config_path else None,
        ckpt=str(ckpt_path) if ckpt_path else None,
        cameras="CPU_TEST_PATTERN" if fixture else "MTGS",
        git_hash=os.environ.get("GIT_HASH", "unknown"),
    )
    (out / "run_metadata.yaml").write_text(yaml.safe_dump(metadata))
    with ExitStack() as stack:
        address = stack.enter_context(services(out / "backend", manifest))
        transform = shared_transform or make_transform(None)
        if shared_policy is not None:
            policy = shared_policy
        elif config_path and ckpt_path:
            from .policy import PolicyWorker

            policy = PolicyWorker(config_path, ckpt_path, use_ema=use_ema)
            stack.callback(policy.close)
            transform = make_transform(policy.cfg)
        elif policy_name == "v4":
            from .v4 import V4

            policy = V4()
            stack.callback(policy.close)
        else:
            policy = constant_speed
        driver = Driver(policy=policy, transform=transform, log=out / "driver")
        driver_server, port = server(driver, 0)
        stack.callback(driver_server.stop, 0)
        mtgs = grpc.server(ThreadPoolExecutor(max_workers=2), options=[("grpc.so_reuseport", 0)])

        def source(name):
            if name != scene:
                raise KeyError(name)
            return data

        renderer = sensor_factory(
            mtgs, source, lambda: [scene], cache_size=1, device="cpu" if fixture else "cuda:0"
        )
        sensorsim_pb2_grpc.add_SensorsimServiceServicer_to_server(renderer, mtgs)
        render_address = f"127.0.0.1:{mtgs.add_insecure_port('127.0.0.1:0')}"
        mtgs.start()
        stack.callback(mtgs.stop, 0)
        catalog = CameraCatalog(None)
        sensor = ExposureSensors(render_address, False, catalog)
        with grpc.insecure_channel(address) as channel:
            vdc = controller_pb2_grpc.VDCServiceStub(channel)
            ts = traffic_pb2_grpc.TrafficServiceStub(channel)
            empty = common_pb2.Empty()
            versions = RolloutMetadata.VersionIds(
                runtime_version=VERSION_MESSAGE,
                sensorsim_version=renderer.get_version(empty, None),
                egodriver_version=driver.get_version(empty, None),
                controller_version=vdc.get_version(empty, timeout=60),
                traffic_version=ts.get_metadata(empty, timeout=60).version_id,
            )
        run, evaluation = unbound(scene, data, out, sensor, versions)
        sensor.traffic = Traffic(address, run.closed_loop_start_us)
        executor = stack.enter_context(
            ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        )
        episode = create_event_rollout(
            unbound=run,
            data_source=data,
            driver=DriverService(f"127.0.0.1:{port}"),
            renderer_service=sensor,
            physics=PhysicsService("", skip=True),
            trafficsim=sensor.traffic,
            controller=ControllerService(address),
            camera_catalog=catalog,
            eval_config=evaluation,
            eval_executor=executor,
        )
        metrics = await episode.run()
        if metrics is None:
            raise ValueError("Missing evaluation")
        return await extract(out, run, metrics, fixture=fixture)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=["dummy", "v4", "custom"])
    p.add_argument("index", type=int, nargs="?", default=None)
    p.add_argument("name", type=str)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=PILOT)
    p.add_argument("--scene", type=str, default=None)
    p.add_argument("--allow-missing-assets", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        p.error("Need a fresh basename")
    if args.policy == "custom" and (not args.config or not args.ckpt):
        p.error("custom policy requires --config and --ckpt")
    logging.basicConfig(level=logging.INFO)
    scenes = json.loads(args.manifest.read_text())["scenes"]
    scene = args.scene if args.scene is not None else scenes[args.index]
    out = Path("work_dirs/alpasim_check") / args.name
    print(
        asyncio.run(
            rollout(
                scene,
                args.manifest,
                out,
                args.policy,
                config_path=args.config,
                ckpt_path=args.ckpt,
                use_ema=not args.no_ema,
                allow_missing_assets=args.allow_missing_assets,
            )
        )
    )
