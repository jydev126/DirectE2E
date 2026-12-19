"""CPU-only protocol integration test. No MTGS pixels or model results."""

import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import sensorsim_pb2 as pb
from alpasim_grpc.v0.sensorsim_pb2_grpc import SensorsimServiceServicer

from .driver import CAMERAS
from .rollout import PILOT, run_episode


class TestPattern(SensorsimServiceServicer):
    def __init__(self, server, source, scenes, cache_size, device):
        assert device == "cpu"
        self.scenes = scenes()

    def get_version(self, request, context):
        return common.VersionId(version_id="CPU_TEST_PATTERN", grpc_api_version=API_VERSION_MESSAGE)

    def get_available_scenes(self, request, context):
        return pb.AvailableScenesReturn(scene_ids=self.scenes)

    def get_available_ego_masks(self, request, context):
        return pb.AvailableEgoMasksReturn()

    def get_available_cameras(self, request, context):
        assert request.scene_id in self.scenes
        result = pb.AvailableCamerasReturn()
        for name in CAMERAS:
            cam = result.available_cameras.add(logical_id=name)
            cam.rig_to_camera.quat.w = 1
            spec = cam.intrinsics
            spec.logical_id, spec.resolution_h, spec.resolution_w = name, 1080, 1920
            p = spec.opencv_pinhole_param
            p.focal_length_x = p.focal_length_y = 1100
            p.principal_point_x, p.principal_point_y = 960, 540
            p.radial_coeffs.extend([0] * 6)
            p.tangential_coeffs.extend([0] * 2)
            p.thin_prism_coeffs.extend([0] * 4)
        return result

    def render_aggregated(self, request, context):
        result = pb.AggregatedRenderReturn()
        for req in request.rgb_requests:
            name = req.camera_intrinsics.logical_id
            assert req.scene_id in self.scenes and name in CAMERAS
            label = f"CPU TEST ONLY  {name}  {req.frame_start_us}"
            image = np.full((1080, 1920, 3), 60, np.uint8)
            cv2.putText(image, label, (40, 520), 0, 2.8, (255, 255, 255), 5)
            result.rgb_returns.add(image_bytes=cv2.imencode(".jpg", image)[1].tobytes())
        return result


if __name__ == "__main__":
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and re.fullmatch(r"cpu-[\w-]+", sys.argv[1])
    logging.basicConfig(level=logging.INFO)
    index = int(sys.argv[2]) if len(sys.argv) == 3 else 0
    assert index in range(6)
    scene = json.loads(PILOT.read_text())["scenes"][index]
    out = Path(os.environ["ALPASIM_RUNTIME"]) / sys.argv[1]
    print(asyncio.run(run_episode(scene, PILOT, out, "dummy", TestPattern, fixture=True)))
    assert not torch.cuda.is_initialized()
    print("PASS CPU event loop with test patterns only")
