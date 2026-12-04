"""Parallel, resumable execution of the upstream BEV-Planner info converter.
Each shard is a complete scene; labels/trajectory math come from upstream.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import multiprocessing as mp
import os
import time
import pickle
import sys
from collections import defaultdict

import mmcv
import numpy as np
from nuscenes import NuScenes
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.prediction import PredictHelper
from nuscenes.utils import splits

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT
os.chdir(REPO)
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO))
from tools.data_converter import nuscenes_converter as conv
from tools.create_data_bev_planner import get_gt

DATA = ROOT / "data/nuscenes"
SHARDS = DATA / ".bevplanner_info_shards"
VERSION = "v1.0-trainval"
NUSC = None
BUS = None
SCENES = None
TRAIN = None
VAL = None

class CachedBus:
    def __init__(self, bus):
        self.bus = bus

    @lru_cache(maxsize=8)
    def get_messages(self, scene_name, message_name, print_warnings=True):
        return self.bus.get_messages(scene_name, message_name, print_warnings)

def atomic_pickle(obj, dest):
    temp = dest.with_suffix(f".tmp-{os.getpid()}")
    with temp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp, dest)

def annotate(info):
    # Equivalent to upstream tools/create_data_bev_planner.py:add_ann_adj_info.
    sample = NUSC.get("sample", info["token"])
    ann_infos = []
    for ann in sample["anns"]:
        entry = NUSC.get("sample_annotation", ann).copy()
        vel = NUSC.box_velocity(entry["token"])
        entry["velocity"] = np.zeros(3) if np.any(np.isnan(vel)) else vel
        ann_infos.append(entry)
    info["ann_infos"] = ann_infos
    boxes, labels, fut, mask, valid, global_boxes = get_gt(
        info, info["fut_traj"], info["fut_traj_valid_mask"])
    # Keep zero-object arrays shaped correctly for LoadGTMotion.
    info["ann_infos"] = dict(
        fut_traj=np.asarray(fut).reshape(-1, 8, 2),
        fut_traj_mask=np.asarray(mask).reshape(-1, 8, 2),
        gt_boxes_2d=info["bboxes2d"], gt_labels_2d=info["labels2d"],
        depths=info["depths"], centers2d=info["centers2d"],
        gt_boxes_3d=boxes, gt_boxes_3d_in_global=global_boxes,
        gt_labels_3d=labels)
    scene = NUSC.get("scene", sample["scene_token"])
    info.update(scene_token=sample["scene_token"],
                map_location=NUSC.get("log", scene["log_token"])["location"],
                scene_name=scene["name"], prev=sample["prev"],
                instance_inds=[NUSC.getind("instance", a["instance_token"]) for a in ann_infos],
                valid_flag=np.asarray(valid, dtype=bool),
                occ_path=f"./data/nuscenes/gts/{scene['name']}/{info['token']}")
    return info

def one_scene(scene_token):
    start = time.monotonic()
    samples = SCENES[scene_token]
    scene_name = NUSC.get("scene", scene_token)["name"]
    path = SHARDS / f"{scene_name}.pkl"
    if path.is_file():
        with path.open("rb") as f:
            infos = pickle.load(f)
        if [i["token"] for i in infos] != [s["token"] for s in samples]:
            raise ValueError(f"Shard tokens mismatched: {path}")
        return scene_name, len(infos), 0.0, "cached"
    try:
        # Parent prints one line per scene instead of interleaved progress bars.
        mmcv.track_iter_progress = lambda values: iter(values)
        tr, va = conv._fill_trainval_infos(NUSC, BUS, TRAIN, VAL, max_sweeps=10, samples=samples)
        infos = [annotate(i) for i in tr + va]
        assert [i["token"] for i in infos] == [s["token"] for s in samples]
        atomic_pickle(infos, path)
    except Exception as exc:
        raise RuntimeError(f"Scene {scene_name}: {exc}") from exc
    return scene_name, len(infos), time.monotonic() - start, "converted"

def main():
    global NUSC, BUS, SCENES, TRAIN, VAL, DATA, SHARDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--data-root",type=Path,required=True)
    args = ap.parse_args()
    DATA=args.data_root.resolve()
    SHARDS=DATA/".bevplanner_info_shards"
    SHARDS.mkdir(exist_ok=True)
    NUSC = NuScenes(version=VERSION, dataroot=str(DATA), verbose=True)
    BUS = CachedBus(NuScenesCanBus(dataroot=str(DATA)))
    TRAIN = {s["token"] for s in NUSC.scene if s["name"] in splits.train}
    VAL = {s["token"] for s in NUSC.scene if s["name"] in splits.val}
    assert (len(TRAIN), len(VAL)) == (700, 150)
    SCENES = defaultdict(list)
    for sample in NUSC.sample:
        SCENES[sample["scene_token"]].append(sample)
    assert set(SCENES) == TRAIN | VAL
    for token, samples in SCENES.items():
        samples.sort(key=lambda sample: sample["timestamp"])
        assert not samples[0]["prev"] and not samples[-1]["next"], token
        assert all(a["next"] == b["token"] and b["prev"] == a["token"]
                   for a,b in zip(samples,samples[1:])), token
    first = next(t for t in SCENES if t in TRAIN)
    # Check the metadata dimensions against actual decoded camera images.
    for key, token in SCENES[first][0]["data"].items():
        if key.startswith("CAM"):
            sd = NUSC.get("sample_data", token)
            im = mmcv.imread(str(DATA / sd["filename"]))
            assert im.shape[:2] == (sd["height"], sd["width"])
    print("Camera metadata dimension check passed.", flush=True)
    NUSC._directe2e_predict_helper = PredictHelper(NUSC)
    print("Cached official PredictHelper index.", flush=True)
    report = one_scene(first)
    print("First scene:", report, flush=True)
    if args.smoke_only:
        return
    tokens = list(SCENES)
    start = time.monotonic()
    todo = [t for t in tokens if not (SHARDS / (NUSC.get("scene", t)["name"] + ".pkl")).exists()]
    print(f"Converting {len(todo)} remaining scenes with {args.workers} fork workers.", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for index, result in enumerate(pool.imap_unordered(one_scene, todo), 1):
            print(f"{index}/{len(todo)} {result} elapsed={time.monotonic()-start:.1f}s", flush=True)
    for part, scene_set, expected, valid_expected in (
        ("train", TRAIN, 28130, None), ("val", VAL, 6019, 5119)):
        merged = []
        for t in tokens:
            if t not in scene_set:
                continue
            with (SHARDS / (NUSC.get("scene", t)["name"] + ".pkl")).open("rb") as f:
                infos = pickle.load(f)
            assert [i["token"] for i in infos] == [s["token"] for s in SCENES[t]]
            merged.extend(infos)
        assert len(merged) == len({i["token"] for i in merged}) == expected
        valid = sum(bool(np.asarray(i["gt_ego_fut_masks"])[:6].all()) for i in merged)
        if valid_expected is not None:
            assert valid == valid_expected, (valid, valid_expected)
        # All 6 keyframes + LiDAR were path-checked per scene in converter.
        dest = DATA / f"bev-next-nuscenes_infos_{part}.pkl"
        atomic_pickle(dict(infos=merged, metadata=dict(version=VERSION)), dest)
        print(f"MERGED {part}: {len(merged)} unique samples, {valid} valid future 3s; {dest}", flush=True)
    print("BEVPlanner info preparation complete.", flush=True)

if __name__ == "__main__":
    main()
