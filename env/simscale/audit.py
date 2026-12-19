"""Full shard join, label and split checks with representative real/synthetic reads."""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from env.e2e.v4_1.data import collate

from env.e2e.v4_data import V4Dataset

from .cache import CHECK, data, road, train_logs
from .mixed import mixed, reviewed_subset
from .review import ANOMALIES, FLAGS, risk


def audit(numbers):
    names = [f"recovery0-hist-{i:03d}" for i in numbers]
    cfg = road.read("configs/e2e/navsim_v4_kinematic.json")
    ds = mixed(V4Dataset(cfg, "train"), cfg["manifests"], names)
    report = dict(shards={}, review=Counter())
    _, split = data.split_config()
    val = {k for k, group in split.items() if group == "val"}
    cfg_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"]) / "navsim/planning/script/config"
    test_path = cfg_root / "common/train_test_split/scene_filter/navtest.yaml"
    test = set(yaml.safe_load(test_path.read_text())["log_names"])
    assert val and test
    logs = set()
    batches, anomalies = [], []
    ids = set()
    start = len(ds.datasets[0])
    for name, part in zip(names, ds.datasets[1:], strict=True):
        info = road.read(part.root / "identity.json")
        archive, arrays = part.handles(os.getpid())
        assert len(archive.namelist()) == 33 * len(part)
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert arrays["sdf"].shape == (len(part), 480, 880)
        assert int(arrays["future_valid"].sum()) == info["future_valid"]
        for r in part.rows:
            assert r["render_risk"] and r["render_review"] == risk(r["id"])
            assert np.isfinite(r["target"]).all() and r["id"] not in ids
            logs.add(r["source_log"])
            ids.add(r["id"])
            report["review"][r["render_review"]] += 1
        marked = {i for i, row in enumerate(part.rows) if row["render_review"] in ANOMALIES}
        kept = reviewed_subset(part).indices
        assert set(kept) == set(range(len(part))) - marked
        anomalies.extend(part.rows[i]["id"] for i in sorted(marked))
        for i in sorted({0, len(part) // 2, len(part) - 1} | marked):
            x, y = next(iter(DataLoader(ds, collate_fn=collate, batch_size=2, sampler=[i, start + i])))
            assert y["is_synthetic"].tolist() == y["render_risk"].tolist() == [False, True]
            assert y["render_anomaly"].tolist() == [False, risk(part.rows[i]["id"]) in ANOMALIES]
            assert y["depth_valid"].tolist() == [True, False] and not y["gt_depth"][1].any()
            assert all(torch.isfinite(v).all() for v in [*x.values(), *y.values()])
            assert x["images"].shape == (2, 4, 8, 3, 256, 704)
            batches.append(
                dict(
                    shard=name,
                    index=i,
                    scene=part.rows[i]["id"],
                    images=list(x["images"].shape),
                    finite=True,
                    **{
                        k: y[k].tolist()
                        for k in ("is_synthetic", "depth_valid", "render_risk", "render_anomaly")
                    },
                )
            )
        start += len(part)
        report["shards"][name] = info
        print(name, len(part), info["future_valid"], info["shard_sha256"], flush=True)
    assert not (logs & val or logs & test) and logs <= train_logs() and not torch.cuda.is_initialized()
    if 0 in numbers:
        assert set(FLAGS) <= ids
    report.update(
        total=len(ids),
        source_logs=len(logs),
        excluded_logs=sorted(logs - train_logs()),
        navtrain_val_logs=len(val),
        navtest_logs=len(test),
        navtrain_val_intersection=len(logs & val),
        navtest_intersection=len(logs & test),
        source_log_names=sorted(logs),
        render_anomaly=len(anomalies),
        render_anomaly_ids=anomalies,
        filter_anomalies=False,
        size_if_filtered=len(ids) - len(anomalies),
        batch_checks=batches,
        mixed_batches=len(batches),
    )
    road.save(CHECK / ("audit-" + "-".join(map(str, numbers)) + ".json"), report)
    print({k: v for k, v in report.items() if k not in ("shards", "source_log_names", "batch_checks")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packages", nargs="+", type=int, choices=range(45))
    audit(p.parse_args().packages)
