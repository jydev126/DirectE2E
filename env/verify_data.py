"""Read-only dataset metadata, one keyframe, and map API checks."""
from pathlib import Path

from nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap

root = Path(__file__).resolve().parent.parent / "data/nuscenes"
nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=False)
sample = nusc.sample[0]
for sensor, token in sample["data"].items():
    if sensor.startswith("CAM") or sensor == "LIDAR_TOP":
        f = root / nusc.get("sample_data", token)["filename"]
        assert f.is_file(), f
print("nuScenes scenes:", len(nusc.scene), "samples:", len(nusc.sample),
      "one 6-camera+LIDAR sample paths present")
map_api = NuScenesMap(dataroot=str(root), map_name="boston-seaport")
print("Map API:", len(map_api.lane), "lanes")
