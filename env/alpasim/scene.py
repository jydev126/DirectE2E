"""Scene-scoped NuPlan cache access shared by the runtime, renderer and CAT-K exporter."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from alpasim_utils.trajdata_data_source import TrajdataDataSource
from trajdata.caching.df_cache import DataFrameCache
from trajdata.caching.env_cache import EnvCache
from trajdata.maps.map_api import MapAPI

from .assets import HOT, sha
from .subset import PILOT

ROOT = HOT.resolve()
PRESET = Path(os.environ["ALPASIM_REPO"]) / "src/wizard/configs/e2e_challenge_nuplan_common/base.yaml"
BASE = yaml.safe_load(PRESET.read_text())
CACHE = ROOT / "catk"


def body_to_local(vectors, yaws):
    # NuPlan ego_pose fields are in the body frame. EventBasedRollout expects
    # map-aligned vectors here and rotates them into the rig before submission.
    result = np.array(vectors, dtype=np.float64, copy=True)
    c, s = np.cos(yaws), np.sin(yaws)
    x, y = vectors[:, 0], vectors[:, 1]
    result[:, 0], result[:, 1] = x * c - y * s, x * s + y * c
    if not np.isfinite(result).all():
        raise ValueError("Invalid NuPlan dynamics")
    return result


def load(scene_id, manifest=PILOT, *, raw_dynamics=False):
    index = json.loads(manifest.read_text())
    if scene_id not in index["scenes"]:
        raise KeyError(scene_id)
    for key in ("nuplan_test", "configs"):
        for name, info in index[key]["files"].items():
            if scene_id in name and sha(ROOT / name) != info["sha256"]:
                raise ValueError(name)
    scene = EnvCache(ROOT).load_scene("nuplan_test", scene_id, 0.1)
    if scene.name != scene_id or scene.dt != 0.1 or scene.env_name != "nuplan_test":
        raise ValueError(scene_id)
    params = BASE["runtime"]["scene_provider"]["trajdata"]["vector_map_params"]
    source = TrajdataDataSource(
        scene=scene,
        scene_cache=DataFrameCache(ROOT, scene),
        map_api=MapAPI(ROOT),
        vector_map_params=params,
        smooth_trajectories=False,
        asset_base_path=str(ROOT / "navtest/assets"),
        asset_folder_resolver=lambda s: s.name,
    )
    if not raw_dynamics:
        rig = source.rig
        for name in (
            "recorded_rig_linear_velocities_in_local",
            "recorded_rig_linear_accelerations_in_local",
        ):
            setattr(rig, name, body_to_local(getattr(rig, name), rig.trajectory.yaws))
    return source


def export(scene_id):
    # Use challenge trajdata and mainline utils_rs (adds Polyline.resample_by_spacing).
    import torch
    from alpasim_trafficsim.catk.scene_adapter import CATKSceneAdapter

    data = load(scene_id)
    rig = data.rig
    stamps = np.asarray(rig.trajectory.timestamps_us)
    cameras = [cam.logical_name for cam in rig.camera_ids]
    expected = [cam["logical_id"] for cam in BASE["runtime"]["simulation_config"]["cameras"]]
    print(scene_id, data.scene.location, len(stamps), stamps[[0, -1]], cameras, flush=True)
    if sorted(cameras) != sorted(expected) or not np.all(np.diff(stamps) == 100000):
        raise ValueError("Unexpected rig or timing")
    if data.map is None or not data.traffic_objects:
        raise ValueError("Require map and traffic")
    env = CATKSceneAdapter(map_polyline_length_k=4).load(data)
    ids = env["env"]["agent_object_ids"]
    if set(ids) != set(data.traffic_objects) or len(ids) != len(set(ids)):
        raise ValueError("Actor identity mismatch")
    if env["map"]["lane_centers"] is None or not torch.isfinite(env["ego"]["xyz"]).all():
        raise ValueError("Invalid map or ego")
    for k in ("ego", "agents"):
        for v in env[k].values():
            if isinstance(v, torch.Tensor) and not v.isfinite().all():
                raise ValueError(k)
    print(
        "traffic",
        len(ids),
        Counter(o.label_class for o in data.traffic_objects.values()),
        "dynamic",
        sum(not o.is_static for o in data.traffic_objects.values()),
        "map",
        list(k for k, v in env["map"].items() if v is not None),
        flush=True,
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / (scene_id + ".pt")
    tmp = dest.with_suffix(".tmp")
    torch.save(env, tmp)
    checked = torch.load(tmp, map_location="cpu", weights_only=True)
    assert checked["metadata"]["scene_id"] == scene_id
    tmp.replace(dest)
    print(dest.name, dest.stat().st_size, sha(dest), flush=True)


if __name__ == "__main__":
    import sys

    for scene in json.loads(PILOT.read_text())["scenes"][: int(sys.argv[1])]:
        export(scene)
