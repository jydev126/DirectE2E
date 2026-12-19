"""Training-only join. Models supply a NAVSIM dataset and AgentInput transform."""

import io
import os
import zipfile
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset

from .cache import CACHE, geo, ROOT, data, frames, road, train_logs
from .review import ANOMALIES, risk


class Images:
    def __init__(self, archive, scene_id):
        self.archive, self.prefix = archive, scene_id + "/"

    def __truediv__(self, path):
        if not path.startswith(self.prefix) or not path.endswith(".jpg"):
            raise ValueError(f"Unexpected image path: {path}")
        return io.BytesIO(self.archive.read("sensor_blobs/" + path))


def masks(synthetic, observed=False):
    return dict(
        render_risk=torch.tensor(synthetic),
        render_anomaly=torch.tensor(observed),
        is_synthetic=torch.tensor(synthetic),
        depth_valid=torch.tensor(not synthetic),
    )


class Real(Dataset):
    def __init__(self, dataset):
        if not dataset.load_depth:
            raise ValueError("Expected a depth-enabled NAVSIM train dataset")
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x, {**y, **masks(False)}


class Synthetic(Dataset):
    def __init__(self, name, transform, empty_labels, *, verify_sha=True):
        if not name or "/" in name:
            raise ValueError(name)
        manifest = ROOT / "manifests" / (name + ".json")
        self.root = CACHE / name
        self.path = ROOT / "shards" / (name + ".zip")
        info = road.read(self.root / "identity.json")
        self.rows = road.read(manifest)["records"]
        if (
            info["frames"] != len(self.rows)
            or info["future"] != "all_per_step"
            or info["extent"] != list(geo.EXTENT)
            or info["resolution"] != geo.RESOLUTION
            or any(r["source_log"] not in train_logs() for r in self.rows)
            or not self.path.is_file()
        ):
            raise ValueError("Invalid shard identity or split")
        if verify_sha:
            if info["manifest_sha256"] != road.sha(manifest) or info["shard_sha256"] != road.sha(
                self.path
            ):
                raise ValueError("Invalid shard identity or split")
            for key in ("sdf", "future_boxes", "future_valid"):
                if road.sha(self.root / (key + ".npy")) != info["sha256"][key]:
                    raise ValueError(f"Invalid {key}")
        else:
            for key in ("sdf", "future_boxes", "future_valid"):
                if not (self.root / (key + ".npy")).is_file():
                    raise ValueError(f"Missing {key}")
        self.transform, self.empty_labels = transform, empty_labels

    @lru_cache(maxsize=4)
    def handles(self, pid):
        return zipfile.ZipFile(self.path), {
            k: np.load(self.root / (k + ".npy"), mmap_mode="r")
            for k in ("sdf", "future_boxes", "future_valid")
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        archive, cache = self.handles(os.getpid())
        row = self.rows[i]
        seq = frames(archive, row)
        # v1.1 constructs Path even when sensors exclude lidar. Never edit the source.
        history = [dict(f, lidar_path="") for f in seq[: data.HISTORY]]
        agent = data.AgentInput.from_scene_dict_list(
            history, Images(archive, row["id"]), data.HISTORY, data.sensor_config()
        )
        x = self.transform(agent)
        y = {k: torch.from_numpy(a[i].copy()) for k, a in cache.items()}
        y["sdf"] = y["sdf"].float()
        y.update(
            target=torch.tensor(row["target"], dtype=torch.float32),
            index=torch.tensor(i),
            has_valid_map=torch.tensor(True),
            **self.empty_labels(x),
            **masks(True, risk(row["id"]) in ANOMALIES),
        )
        return x, y


def reviewed_subset(part):
    """Exclude only observed anomalies without changing the cache row numbers."""
    return Subset(part, [i for i, row in enumerate(part.rows) if risk(row["id"]) not in ANOMALIES])


def mixed(
    dataset,
    manifests,
    names,
    transform=data.features,
    empty_labels=None,
    *,
    filter_anomalies=False,
    verify_sha=True,
):
    rows = road.manifest(manifests, "train")
    if dataset.tokens != [r["token"] for r in rows] or any(r["log"] not in train_logs() for r in rows):
        raise ValueError("NAVSIM train split mismatch")
    parts = [Real(dataset)]
    seen = set()
    for name in names:
        part = Synthetic(name, transform, empty_labels or v4_empty, verify_sha=verify_sha)
        ids = {r["id"] for r in part.rows}
        if len(ids) != len(part) or seen & ids:
            raise ValueError("Duplicate SimScale rows")
        parts.append(reviewed_subset(part) if filter_anomalies else part)
        seen.update(ids)
    return ConcatDataset(parts)


def v4_empty(x):
    """Only V4-specific placeholders. They never participate in synthetic loss."""
    result = dict(
        pseudo=torch.zeros(6, 8, 2),
        pseudo_valid=torch.zeros(6, dtype=torch.bool),
        sample_weight=torch.tensor(0.0),
    )
    for name, key in (
        [("front", "gt_depth_front"), ("images", "gt_depth_other")]
        if "front" in x
        else [("images", "gt_depth")]
    ):
        _, n, _, h, w = x[name].shape
        result[key] = torch.zeros(n, h // 16, w // 16)
    return result
