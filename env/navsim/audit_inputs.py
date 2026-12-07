"""Check all explicit four-sweep camera references for an official NAVSIM split."""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import yaml


def audit(split_name):
    split_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config/common/train_test_split"
    manifest = yaml.safe_load((split_root / f"scene_filter/{split_name}.yaml").read_text())
    split = yaml.safe_load((split_root / f"{split_name}.yaml").read_text())["data_split"]
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    tokens = set(manifest["tokens"])
    cameras = ("CAM_F0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_R0", "CAM_R1", "CAM_R2", "CAM_B0")
    found = set()
    missing_examples = []
    missing_images = non_identity = history_frame_count = 0
    for index, name in enumerate(manifest["log_names"]):
        with (root / "navsim_logs" / split / f"{name}.pkl").open("rb") as stream:
            frames = pickle.load(stream)
        history = set()
        for i, frame in enumerate(frames):
            token = frame["token"]
            if token not in tokens:
                continue
            if i < 3 or i + manifest["num_future_frames"] >= len(frames) or not frame["roadblock_ids"]:
                continue
            if token in found:
                raise ValueError(f"Duplicate sample token {token}")
            history.update(range(i - 3, i + 1))
            found.add(token)
        contents = {}
        for i in history:
            frame = frames[i]
            history_frame_count += 1
            non_identity += int(not np.array_equal(frame["lidar2ego"], np.eye(4)))
            for camera in cameras:
                path = frame["cams"][camera]["data_path"]
                directory, filename = os.path.split(path)
                if directory not in contents:
                    folder = root / "sensor_blobs" / split / directory
                    contents[directory] = set(os.listdir(folder)) if folder.is_dir() else set()
                if filename not in contents[directory]:
                    missing_images += 1
                    if len(missing_examples) < 5:
                        missing_examples.append(path)
        if (index + 1) % 100 == 0:
            print(f"{index + 1}/{len(manifest['log_names'])} logs, {len(found)} samples", flush=True)
    return dict(split=split_name, official_tokens=len(tokens), eligible_tokens=len(found),
                log_files=len(manifest["log_names"]), missing_tokens=len(tokens - found),
                unique_history_frames=history_frame_count, image_references=8 * history_frame_count,
                missing_image_names=missing_images, examples=missing_examples, nonidentity_lidar2ego=non_identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("navtrain", "navtest"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if result["missing_tokens"] or result["missing_image_names"] or result["nonidentity_lidar2ego"]:
        raise SystemExit(1)
