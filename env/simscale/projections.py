"""Compare same-time boxes and map boundaries against the raw perturbed views."""

import os
import pickle
import zipfile
from itertools import product

import cv2
import numpy as np
from pyquaternion import Quaternion

from .cache import CACHE, CHECK, ROOT, data, frames, road

CORNERS = np.array(list(product((-1.0, 1.0), repeat=3))) * 0.5
EDGES = [(a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]


def offsets(seq, log):
    with open(f"{os.environ['OPENSCENE_DATA_ROOT']}/navsim_logs/trainval/{log}.pkl", "rb") as stream:
        original = {g["token"]: g for g in pickle.load(stream)}
    result = []
    for f in seq[3:]:
        g = original[f["token"].split("-")[0]]
        if abs(f["timestamp"] - g["timestamp"]) > 50000:
            raise ValueError("Unsynchronized source")
        # SimScale's auxiliary 4x4 has a zero bottom row. Use the NAVSIM pose fields.
        delta = np.asarray(f["ego2global_translation"]) - g["ego2global_translation"]
        result.append(float(delta @ Quaternion(g["ego2global_rotation"]).rotation_matrix[:, 1]))
    return result


def boundary(grid):
    contours, _ = cv2.findContours((grid > 0).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        uv = c[:, 0]
        ok = ((uv > 0) & (uv < (np.array(grid.shape[::-1]) - 1))).all(1)
        xy = (uv + 0.5) * 0.25 - [20, 60]
        points = np.column_stack([xy, np.zeros(len(xy))])
        yield np.stack([points, np.roll(points, 1, 0)], 1)[ok & np.roll(ok, 1)]


def box_edges(box):
    x, y, z, length, width, height, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    points = CORNERS * [length, width, height] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
    return points[np.array(EDGES)]


def draw(img, cam, lines, color, thickness, distort):
    xyz = (lines - cam["sensor2lidar_translation"]) @ cam["sensor2lidar_rotation"]
    good = (xyz[..., 2] > 0.45) & (np.abs(xyz[..., :2]) < xyz[..., 2:] * [1.12, 0.83]).all(-1)
    xyz = xyz[good.all(1)]
    if not len(xyz):
        return
    uv, _ = cv2.projectPoints(
        xyz.reshape(-1, 3),
        np.zeros(3),
        np.zeros(3),
        cam["cam_intrinsic"],
        cam["distortion"] if distort else None,
    )
    cv2.polylines(
        img, list(np.rint(uv).astype("int32").reshape(-1, 2, 2)), False, color, thickness, cv2.LINE_AA
    )


def overlays(seq, cache, i):
    ann = seq[3]["anns"]
    boxes = ann["gt_boxes"]
    order = np.argsort(np.linalg.norm(boxes[:, :2], axis=1), kind="stable")
    ids = [j for j in order if np.isfinite(boxes[j]).all() and (boxes[j, 3:6] > 0).all()]
    groups = [(np.concatenate(list(boundary(cache["sdf"][i]))), (0, 220, 255), 4)]
    for t, color in [(7, (255, 70, 240)), (1, (255, 190, 40))]:
        edges = []
        # Future slots are in the order of valid annotations at this timestamp.
        future = np.asarray(seq[4+t]["anns"]["gt_boxes"]).reshape(-1, 7)
        future = future[np.isfinite(future).all(1) & (future[:, 3:6] > 0).all(1)]
        for k, raw in zip(np.flatnonzero(cache["future_valid"][i, :, t]), future, strict=True):
            x, y, length, width, yaw = cache["future_boxes"][i, k, t]
            edges.append(box_edges([x, y, raw[2], length, width, raw[5], yaw]))
        if edges:
            groups.append((np.concatenate(edges), color, 2))
    if ids: groups.append((np.concatenate([box_edges(boxes[j]) for j in ids]), (60, 255, 60), 3))
    return groups


def main():
    cv2.setNumThreads(1)
    name = "recovery0-32"
    out = CHECK / "projections"
    out.mkdir(parents=True, exist_ok=True)
    rows = road.read(ROOT / "manifests" / (name + ".json"))["records"]
    root = CACHE / name
    cache = {k: np.load(root / (k + ".npy")) for k in ("sdf", "future_boxes", "future_valid")}
    records = []
    with zipfile.ZipFile(ROOT / "shards" / (name + ".zip")) as archive:
        for i, row in enumerate(rows):
            seq = frames(archive, row)
            dy = offsets(seq, row["source_log"])
            records.append(dict(index=i, id=row["id"], lateral_m=dy))
        for item in sorted(records, key=lambda r: -abs(r["lateral_m"][0]))[:8]:
            i = item["index"]
            seq = frames(archive, rows[i])
            groups = overlays(seq, cache, i)
            dy = item["lateral_m"][0]
            images = {"raw": [], "calib": [], "pinhole": []}
            for camera in data.CAMERAS:
                cam = seq[3]["cams"][camera.upper()]
                raw = cv2.imdecode(
                    np.frombuffer(archive.read("sensor_blobs/" + cam["data_path"]), np.uint8), 1
                )
                assert raw.shape == (1080, 1920, 3)
                for mode, tiles in images.items():
                    img = raw.copy()
                    if mode != "raw":
                        for lines, color, thickness in groups:
                            draw(img, cam, lines, color, thickness, mode == "calib")
                    tile = cv2.resize(img, (800, 450), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(tile, (0, 0), (800, 26), (15, 15, 15), -1)
                    cv2.putText(
                        tile,
                        f"{i:02d} {camera}  dy={dy:+.2f}m  {mode}   road/yellow now/green +1s/blue +4s/pink",
                        (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.47,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    tiles.append(tile)
            for mode, tiles in images.items():
                sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
                if not cv2.imwrite(
                    str(out / f"{i:02d}-{mode}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]
                ):
                    raise OSError(out)
            item["projected"] = True
            print(i, np.round(item["lateral_m"], 2))
    road.save(out / "offsets.json", records)


if __name__ == "__main__":
    main()
