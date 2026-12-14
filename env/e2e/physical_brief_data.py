"""CPU-only navtrain-val inputs for the cross-stage report. Run from the repo root.

source env/navsim-env.sh
CUDA_VISIBLE_DEVICES="" python -m env.e2e.physical_brief_data
Reads fixed predictions and caches. No model, training, score fitting or test data.
"""
import hashlib
import lzma
import pickle
from pathlib import Path

import numpy as np
import shapely as sh
from shapely.affinity import affine_transform

from env.e2e.listwise_cache import METRICS, digest, read
from env.e2e.v3_road_dac import (LAYERS, SAMPLING, PDMSimulator, Trajectory, corners,
                                get_trajectory_as_array, no_device, outside, transform_trajectory)
from env.navsim.build_road_sdf_v4 import LAYERS as ROAD_LAYERS

EVAL = Path("eval_results/e2e")
V3 = EVAL / "navsim_v3_potential"
RANK = "navsim_depth_listwise_scorer"
GATE = Path("work_dirs/e2e/navsim_v4_kinematic/gate_a")
SDF = Path("work_dirs/navsim/road_sdf_v4_76m")
OLD = Path("work_dirs/navsim/v2a/cache")
# Targeted illustrations from the previously audited selected, tracking-only group.
CASES = ("8921a96797395772", "3e51c079734f53a0")
EQ = np.testing.assert_array_equal


def selected_tables(out, prefix, metrics, ade, choices):
    assert metrics.shape == (18179, 64, 7) and ade.shape == metrics.shape[:2]
    assert np.isfinite(metrics).all() and np.isfinite(ade).all()
    nc, dac, zero = (metrics[..., j] == 0 for j in (0, 1, 6))
    assert not ((nc | dac) & ~zero).any()
    events = (dac & ~nc, nc & ~dac, nc & dac, zero & ~(nc | dac))
    out[prefix + "_events"] = np.stack([x.sum(1) for x in events], 1)
    EQ(out[prefix + "_events"].sum(1), zero.sum(1))
    out[prefix + "_oracle"] = metrics[..., 6].max(1)
    for name, idx in choices.items():
        assert idx.shape == (len(metrics),) and idx.min() >= 0 and idx.max() < 64
        pick = np.arange(len(idx)), idx
        out[name] = np.column_stack([metrics[pick], ade[pick]])


def frozen_scores(out):
    root = Path("work_dirs/e2e") / RANK / "all64/val"
    shards = sorted(root.glob("shard_*.npz"))
    assert len(shards) == 72
    keys = ("tokens", "ego_status", "metrics", "ade", "selected")
    data = {k: [] for k in keys}
    for p in shards:
        assert digest(p) == read(p.with_suffix(".json"))["sha256"]
        with np.load(p) as d:
            EQ(d["metric_names"], METRICS)
            for k in keys:
                data[k].append(d[k])
    data = {k: np.concatenate(v) for k, v in data.items()}
    EQ(data["tokens"], out["tokens"])
    EQ(data["ego_status"][:, :2], out["velocity"])
    with np.load(EVAL / RANK / "val_diagnostics/diagnostic_selections.npz") as sel:
        EQ(sel["tokens"], out["tokens"])
        EQ(sel["native"], data["selected"])
        selected_tables(out, "depth", data["metrics"], data["ade"],
                        {"native": sel["native"], "listwise": sel["default"], "list_oof": sel["oof"]})
    assert abs(out["listwise"][:, 6].mean(dtype=float) - .8817768649936503) < 1e-12


def geometry(cache, layers, origin, rot):
    area = cache.drivable_area_map
    polys = [area._geometries[j] for j in area.get_indices_of_map_type(list(layers))]
    combined = sh.union_all([p if p.is_valid else sh.make_valid(p) for p in polys])
    region = affine_transform(combined, [*rot.T.ravel(), *(-origin @ rot)])
    return polys, region


def illustration(out, token, cache, op, cl, mode, identity, road):
    origin = op[0, :2]
    c, s = np.cos(op[0, 2]), np.sin(op[0, 2])
    rot = np.array([[c, -s], [s, c]])
    polys, region = geometry(cache, LAYERS, origin, rot)
    _, road_region = geometry(cache, ROAD_LAYERS, origin, rot)
    poses = np.stack([op, cl])
    xy = (poses[..., :2] - origin) @ rot
    car = corners(poses)
    bad = outside(polys, car)
    assert not bad[0].any() and bad[1].any()
    t = int(np.flatnonzero(bad[1].any(-1))[0])
    local = (car - origin) @ rot
    distances = sh.distance(sh.points(local), region.boundary)
    margins = np.where(bad, -distances, distances).min(-1)
    assert (margins[0] > 0).all() and margins[1, t] < 0
    idx = identity["tokens"].index(token)
    assert identity["splits"][idx] == "val"
    shard = SDF / f"shards/{idx // 256:04d}.npy"
    assert digest(shard) == road["shards"][idx // 256]["sha256"]
    prefix = token + "_"
    for k, x in dict(mode=mode, xy=xy, corners=local, bad=bad, t=t, margins=margins,
                     yaw=poses[..., 2] - op[0, 2], area=sh.to_geojson(region),
                     road=sh.to_geojson(road_region), sdf=np.load(shard, mmap_mode="r")[idx % 256],
                     old=np.load(OLD / "sdf.npy", mmap_mode="r")[idx]).items():
        out[prefix + k] = x


def replay(out, poses, selected, metrics, records):
    """Repeat Gate A's official tracking protocol on trained V3-A coordinates."""
    identity = read(OLD / "identity.json")
    road = read(SDF / "manifest.json")
    gate = read(GATE / "summary.json")
    assert digest(SDF / "manifest.json") == gate["road_manifest"]
    assert digest(OLD / "identity.json") == read(SDF / "identity.json")["row_identity"]
    assert digest(GATE / "anchor_val.npz") == gate["trace_sha256"]
    with np.load(GATE / "anchor_val.npz") as a:
        EQ(a["tokens"], out["tokens"])
        EQ(a["speed"], out["velocity"])
        indices = a["indices"]
    assert len(set(indices)) == 500
    traces = []
    for i in [*indices, *[list(out["tokens"]).index(tok) for tok in CASES]]:
        rec = records[i]
        token = rec["token"]
        assert rec["split"] == "val" and "navtest" not in rec["path"]
        blob = Path(rec["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == rec["sha256"]
        cache = pickle.loads(lzma.decompress(blob))
        ego = cache.ego_state
        np.testing.assert_allclose(ego.dynamic_car_state.rear_axle_velocity_2d.array,
                                   out["velocity"][i], rtol=0, atol=1e-5)
        op = np.stack([get_trajectory_as_array(transform_trajectory(Trajectory(poses=p), ego),
                                              SAMPLING, ego.time_point) for p in poses[i]])
        ref = get_trajectory_as_array(cache.trajectory, SAMPLING, ego.time_point)
        cl = PDMSimulator(SAMPLING).simulate_proposals(np.concatenate([ref[None], op]), ego)[1:]
        if len(traces) < len(indices):
            delta = cl[..., :2] - op[..., :2]
            lat = delta[..., 1]*np.cos(op[..., 2]) - delta[..., 0]*np.sin(op[..., 2])
            traces.append(np.stack([np.linalg.norm(delta, axis=-1), np.abs(lat)], -1))
            if len(traces) % 100 == 0:
                print("V3-A tracking", len(traces), flush=True)
        else:
            k = selected[i]
            assert metrics[i, k, 1] == metrics[i, k, 6] == 0 and metrics[i, k, 0] != 0
            illustration(out, token, cache, op[k], cl[k], k, identity, road)
    out["indices"] = indices
    out["traces"] = np.stack(traces)
    assert out["traces"].shape == (500, 64, 41, 2) and np.isfinite(out["traces"]).all()
    with np.load(V3 / "kinematic_diag/trajectory_metrics.npz") as audit:
        for token in CASES:
            m = (audit["token"] == token) & audit["is_a"]
            assert m.sum() == 1 and audit["K"][m].item() == 3
            assert audit["mode"][m].item() == out[token + "_mode"]
            assert audit["t_fail"][m].item() == out[token + "_t"] / 10
            assert audit["open_side_lat_signed_to_error"][m].item() > max(
                audit["heading_lat_abs"][m].item(), audit["travel_lat_abs"][m].item())
            np.testing.assert_allclose(audit["min_margin"][m].item(),
                                       out[token + "_margins"][0].min(), atol=1e-6)


def main():
    no_device()
    index = Path("work_dirs/navsim/metric_cache_navtrain/token_index.json")
    for p, sha in read(V3 / "kinematic_diag/run.json")["inputs"].items():
        assert digest(p) == sha
    records = [r for r in read(index)["records"] if r["split"] == "val"]
    tokens = np.array([r["token"] for r in records])
    assert len(set(tokens)) == 18179
    with (np.load(V3 / "epoch_8/candidates.npz") as c,
          np.load(V3 / "epoch_8/official.npz") as v, np.load(V3 / "oof.npz") as oof):
        for d in c, v, oof:
            EQ(tokens, d["tokens"])
        EQ(v["names"], METRICS)
        out = dict(tokens=tokens, velocity=c["ego"][:, :2], names=[*METRICS, "ADE"])
        metrics, selected, poses = v["metrics"], c["selected"], c["poses"]
        selected_tables(out, "v3", metrics, c["ade"], {"v3": selected, "v3_oof": oof["selected"]})
    frozen_scores(out)
    print("val tables verified", flush=True)
    replay(out, poses, selected, metrics, records)
    no_device()
    dst = EVAL / "physical_planning_brief/val.npz"
    dst.parent.mkdir(exist_ok=True)
    np.savez_compressed(dst, **out)
    print(dst, digest(dst))


if __name__ == "__main__":
    main()
