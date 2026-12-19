"""Only read frozen V4 assets. Keep derived artifacts under OUT."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path("eval_results/e2e/p0_v4_audit")
ROOT = Path("eval_results/e2e/navsim_v4_kinematic/epoch_8")
CONFIG = Path("configs/e2e/navsim_v4_kinematic.json")
N = 18179
NAMES = ["NC", "DAC", "EP", "TTC", "Comfort", "DDC", "PDMS"]
eq = np.testing.assert_array_equal


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_out(name, data):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def load_frozen():
    geo, official = (read(ROOT / f"{s}.json") for s in ("geometry", "official"))
    assert geo["epoch"] == official["epoch"] == 8
    assert geo["checkpoint_sha256"] == official["checkpoint_sha256"] == (
        "bf3a9bdd51140004358631190a221444f2e175cb467eeb8a3398ab182aec5ba3")
    assert digest(ROOT / "candidates.npz") == geo["candidates_sha256"] == official["candidates_sha256"]
    assert digest(ROOT / "official.npz") == official["sha256"]
    with np.load(ROOT / "candidates.npz") as c, np.load(ROOT / "official.npz") as o:
        v = dict(c)
        eq(v["tokens"], o["tokens"])
        eq(o["names"], NAMES)
        m = o["metrics"]
    eq(v["index"], np.arange(N))
    eq(v["score"].argmax(1), v["selected"])
    assert len(set(v["tokens"])) == N and v["poses"].shape == (N,64,8,3)
    assert v["z_safe"].shape == v["y"].shape == (N,64,3)
    assert m.shape == (N,64,7) and np.isfinite(m).all() and np.isin(v["y"], [0,1]).all()
    assert all(np.isfinite(a).all() for k,a in v.items() if k != "tokens")
    value = m[np.arange(N), v["selected"], 6].mean(dtype=float)
    assert abs(value - official["health"]["selected"]) < 1e-12
    return v, m, geo, official
