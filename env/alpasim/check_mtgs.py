"""Load real MTGS geometry and the eight wire camera calibrations on CPU. No rendering."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from alpasim_grpc.v0.sensorsim_pb2 import RGBRenderRequest
from alpasim_mtgs.server.artifact_adapter import (
    get_available_cameras_from_data_source,
    rgb_render_request_to_render_state,
)
from alpasim_mtgs.server.servicer import MTGSSensorsimService

from .assets import HOT, sha
from .driver import CAMERAS, calibration
from .scene import PILOT, load


def check():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    cv2.setNumThreads(1)
    manifest = json.loads(PILOT.read_text())
    scenes = manifest["scenes"]
    files = manifest["part001"]["files"]
    service = MTGSSensorsimService(None, load, lambda: scenes, cache_size=1, device="cpu")
    reports = []
    for scene in scenes:
        names = [k for k in files if k.startswith("navtest/assets/" + scene + "/")]
        if not names or any(sha(HOT / k) != files[k]["sha256"] for k in names):
            raise ValueError(scene)
        renderer = service.get_renderer(scene)
        manager = renderer.asset_manager
        if not manager.video_scene_dict or not manager.background_asset_dict:
            raise ValueError(scene)
        specs = get_available_cameras_from_data_source(manager)
        cams = {cam.logical_id: calibration(cam) for cam in specs}
        if len(specs) != 8 or set(cams) != set(CAMERAS):
            raise ValueError("Missing or unexpected camera")
        headings = {}
        for key, (shape, k, d, c2e) in cams.items():
            assert shape == (1080, 1920) and np.isfinite(c2e).all()
            np.testing.assert_allclose(c2e[:3, :3].T @ c2e[:3, :3], np.eye(3), atol=1e-5)
            headings[key] = float(np.rad2deg(np.arctan2(c2e[1, 2], c2e[0, 2])))
        front = cams["CAM_F0"][-1]
        print(
            "CAM_F0",
            scene,
            "camera_to_ego t",
            front[:3, 3].tolist(),
            "optical z",
            front[:3, 2].tolist(),
            flush=True,
        )
        if (
            front[0, 2] < 0.9
            or abs(headings["CAM_F0"]) > 15
            or abs(headings["CAM_B0"]) < 150
            or min(headings["CAM_L" + str(i)] for i in range(3)) < 0
            or max(headings["CAM_R" + str(i)] for i in range(3)) > 0
        ):
            raise ValueError(f"Camera orientation mismatch {headings}")
        # Independently compare RPC calibration to the actual rasterizer's
        # camera stack before CUDA dispatch, using identity for ego_to_world.
        request = RGBRenderRequest(scene_id=scene)
        request.ego_pose.start_pose.quat.w = 1
        state = rgb_render_request_to_render_state(request, manager)
        matrices, _, _, dims = renderer.set_sensors(state["cameras"], torch.eye(4))
        assert dims == dict(height=1080, width=1920) and len(matrices) == 8
        diffs = {}
        for name, i in renderer.sensor_mapping.items():
            expected = cams[name][-1]
            diffs[name] = float(np.max(abs(expected - matrices[i].numpy())))
        data = load(scene)
        source_tracks = set(data.traffic_objects)
        mtgs_tracks = set(renderer.mtgs_agent2states) - {"ego"}
        alignment = dict(
            max_matrix_error=max(diffs.values()),
            tracks=len(source_tracks),
            matched=len(source_tracks & mtgs_tracks),
            no_motion_asset=sorted(source_tracks - mtgs_tracks),
            extra_assets=sorted(mtgs_tracks - source_tracks),
        )
        unresolved = {}
        for token in sorted(source_tracks - mtgs_tracks):
            item = data.traffic_objects[token]
            tr = item.trajectory
            ts = tr.timestamps_us
            ego = data.rig.trajectory.interpolate(ts).positions
            model_name = renderer.submodel_names.get(token)
            model = renderer.gaussian_models[model_name] if model_name else None
            unresolved[token] = dict(
                in_model=model is not None,
                static_in_log=bool(model.static_in_log) if model is not None else None,
                node_type=renderer.node_types.get(token),
                source_static=bool(item.is_static),
                t_range=[int(ts[0]), int(ts[-1])],
                min_ego_m=float(np.linalg.norm(tr.positions[:, :2] - ego[:, :2], axis=-1).min()),
                displacement_m=float(np.linalg.norm(tr.positions[-1, :2] - tr.positions[0, :2])),
            )
        alignment["unresolved"] = unresolved
        print("render calibration", scene, alignment, flush=True)
        if alignment["max_matrix_error"] > 1e-5:
            raise ValueError("Driver and renderer extrinsics differ")
        assert not torch.cuda.is_initialized()
        reports.append(
            dict(
                scene=scene,
                models=renderer.num_submodels,
                files=len(names),
                alignment=alignment,
                camera_yaw_deg=headings,
                front_translation_m=front[:3, 3].tolist(),
                front_optical_axis=front[:3, 2].tolist(),
                foreground=len(manager.foreground_assets),
            )
        )
        print(reports[-1], flush=True)
        del renderer, manager
    (Path(os.environ["ALPASIM_RUNTIME"]) / "mtgs_alignment.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )


if __name__ == "__main__":
    check()
