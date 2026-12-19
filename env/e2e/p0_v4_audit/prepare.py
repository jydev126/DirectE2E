"""One-time CPU join and paired open-loop/LQR replay for A0 NC/DAC failures."""
import argparse
import gc
import hashlib
import lzma
import multiprocessing as mp
import pickle
import sys
from types import ModuleType
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from common import CONFIG, OUT, ROOT, N, csv_out, digest, eq, load_frozen, read, save
from env.e2e.v4_data import V4Dataset
from env.e2e.v3_data import manifest
from env.e2e import v3_road_dac as geom
from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_scorer as api

# Import the exact V4 label functions without initializing a detector.
heads = ModuleType("p0_heads")
heads.__path__ = [str(Path("mmdet3d/models/fbbev/planner_head").resolve())]
sys.modules[heads.__name__] = heads
from p0_heads import navsim_v4_planner_head as v4


def interpolate(expr, w, x, einsum=torch.einsum):
    # Same TF32 operand convention as env/e2e/frozen64_roadlabels.py.
    def tf32(a):
        return ((a.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)
    assert expr == "st,bkt->bks"
    return einsum(expr, tf32(w), tf32(x))


@torch.no_grad()
def labels(ds, ids):
    bike = v4.KinematicBicycle()
    records = {}
    for chunk in np.array_split(ids, (len(ids)+31)//32):
        k = v["selected"][chunk]
        y = torch.utils.data.default_collate([ds.labels(int(i), torch.zeros(8,3)) for i in chunk])
        z = torch.from_numpy(v["z_control"][chunk,k,None])
        ego = torch.from_numpy(v["ego"][chunk])
        with patch.object(torch, "einsum", interpolate):
            layer = bike(z, ego[:,0])
        poses = torch.from_numpy(v["poses"][chunk,k,None])
        err = abs(layer["traj_8"] - poses).flatten(1).amax(1)
        assert err.max() < .05
        # Exact saved 8 knots. The 20 integrated road points are reconstructed,
        # so compare all labels with the actual forward-time export.
        layer["traj_8"] = poses
        actual = v4.geometric_targets(layer, y, ego)[:,0].numpy()
        eq(actual, v["y"][chunk,k])
        road, ok = v4.road_distance(layer["traj_20"], y)
        col, _, good = v4.vehicle_distance(poses, y, True)
        d = road.masked_fill(~ok, torch.inf).flatten(1).amin(1)
        c = col.masked_fill(~good.unsqueeze(-2), torch.inf).flatten(1).amin(1)
        for j,i in enumerate(chunk):
            records[i] = dict(cpu_knot_max_abs=float(err[j]), train_R=int(actual[j,0]),
                              train_C=int(actual[j,1]), train_H=int(actual[j,2]),
                              train_road_min_m=float(d[j]), train_col_min_m=float(c[j]))
    return records


def contacts(scorer, j):
    """All geometric contacts, and the subset that can zero NC (official fault rules)."""
    obs = scorer._observation
    area = api.EgoAreaIndex
    initial = set(obs.collided_track_ids)
    seen = set(initial)
    hit, fault, other = {}, {}, {}
    for t, body in enumerate(scorer._ego_polygons[j]):
        layer = obs[t]
        for token in sorted(layer.intersects(body)):
            if obs.red_light_token in token or token in initial:
                continue
            obj = obs.unique_objects[token]
            if obj.tracked_object_type not in api.AGENT_TYPES:
                other.setdefault(token, []).append(t)
                continue
            hit.setdefault(token, []).append(t)
            if token in seen:
                continue
            kind = api.get_collision_type(scorer._states[j,t], body, obj, layer[token]).name
            crossing = any(scorer._ego_areas[j,t,a] for a in (area.MULTIPLE_LANES,area.NON_DRIVABLE_AREA))
            if kind in ("ACTIVE_FRONT_COLLISION","STOPPED_TRACK_COLLISION") or (
                    kind == "ACTIVE_LATERAL_COLLISION" and crossing):
                fault[token] = t
            seen.add(token)
    assert bool(fault) == (scorer._multi_metrics[api.MultiMetricIndex.NO_COLLISION,j] == 0)
    return hit, fault, other


def replay(i):
    geom.no_device()
    record = metrics_index[i]
    buf = Path(record["path"]).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == record["sha256"]
    cache = pickle.loads(lzma.decompress(buf))
    init = cache.ego_state
    k = v["selected"][i]
    sampling = geom.SAMPLING

    def array(tr):
        return geom.get_trajectory_as_array(tr, sampling, init.time_point)

    raw = array(geom.transform_trajectory(geom.Trajectory(poses=v["poses"][i,k]), init))
    assert raw.shape == (41,11)
    sim = geom.PDMSimulator(sampling).simulate_proposals(np.stack([array(cache.trajectory),raw]),init)
    # Never evaluate responsibility with transform_trajectory's all-zero future speeds.
    # Contact geometry uses only SE2. Add a finite-difference speed counterfactual
    # and one holding tracked speeds fixed to isolate the pose change.
    free = raw.copy()
    free[1:,3:5] = np.diff(raw[:,:2], axis=0) / .1
    pose_only = sim[1].copy()
    pose_only[:,:3] = raw[:,:3]
    scorer = api.PDMScorer(sampling, api.PDMScorerConfig())
    args = (cache.observation,cache.centerline,cache.route_lane_ids,cache.drivable_area_map)
    pdms = scorer.score_proposals(sim, *args)
    a, b = scorer._multi_metrics, scorer._weighted_metrics
    u, w = api.MultiMetricIndex, api.WeightedMetricIndex
    result = [a[u.NO_COLLISION,1], a[u.DRIVABLE_AREA,1], b[w.PROGRESS,1], b[w.TTC,1],
              b[w.COMFORTABLE,1], b[w.DRIVING_DIRECTION,1], pdms[1]]
    np.testing.assert_allclose(result, m[i,k], atol=1e-6, rtol=0)
    # NC and DAC are proposal-local. No joint normalization of EP.
    scorer._reset(np.stack([free,pose_only,sim[1]]), *args)
    scorer._calculate_ego_area()
    scorer._calculate_no_at_fault_collision()
    scorer._calculate_drivable_area_compliance()
    nc, dac = scorer._multi_metrics[[u.NO_COLLISION,u.DRIVABLE_AREA]]
    eq([nc[2], dac[2]], m[i,k,:2])
    hit, fault, other = contacts(scorer, 0)
    _, tracked_fault, _ = contacts(scorer, 2)
    area = scorer._ego_areas[:,:,api.EgoAreaIndex.NON_DRIVABLE_AREA]
    eq(area[0], area[1])
    steps = sorted({t for times in hit.values() for t in times})
    same = sorted({t for tok in tracked_fault for t in hit.get(tok, [])})
    row = dict(index=i, token=record["token"], log=record["log"], winner=k,
               NC=nc[2], DAC=dac[2], PDMS=m[i,k,6],
               open_NC_fd=nc[0], open_NC_fixed_speed=nc[1], open_DAC=dac[0],
               open_agent_hit=int(bool(steps)), open_other_hit=int(bool(other)),
               open_same_hit=int(bool(same)), open_fault_ids=" ".join(sorted(fault)),
               tracked_fault_ids=" ".join(sorted(tracked_fault)),
               open_agent_steps=" ".join(map(str,steps)), open_same_steps=" ".join(map(str,same)),
               tracked_fault_steps=" ".join(map(str,sorted(tracked_fault.values()))),
               open_offroad_steps=" ".join(map(str,np.flatnonzero(area[0]))),
               tracked_offroad_steps=" ".join(map(str,np.flatnonzero(area[2]))),
               max_tracking_xy_m=np.linalg.norm(raw[:,:2]-sim[1,:,:2],axis=1).max(),
               sparse_agent_hit=int(any(t and t%5==0 for t in steps)),
               sparse_same_hit=int(any(t and t%5==0 for t in same)),
               sparse_offroad=int(area[0,2::2].any()), **verified[i])
    geom.no_device()
    return row


def prepare(probe, workers):
    global v, m, metrics_index, verified
    torch.set_num_threads(1)
    geom.no_device()
    v, m, geo, info = load_frozen()
    cfg = read(CONFIG)
    ds = V4Dataset(cfg, "val")
    rows = manifest(cfg["manifests"], "val")
    assert digest(Path(cfg["manifests"])/"val_manifest.json") == geo["manifest_sha256"]
    eq(v["tokens"], ds.tokens)
    assert digest(cfg["metric_index"]) == read(ROOT.parent/"official_summary.json")["metric_index_sha256"]
    metrics_index = [r for r in read(cfg["metric_index"])["records"] if r["split"]=="val"]
    for r, src in zip(rows, metrics_index, strict=True):
        assert r["token"] == src["token"] and r["log"] == src["log"] and r["metric_cache"] == src["path"]
    chosen = m[np.arange(N), v["selected"]]
    ids = np.flatnonzero((chosen[:,:2]==0).any(1))
    print("joined", len(ds), "events", len(ids), "NC,DAC", (chosen[:,:2]==0).sum(0))
    trial = np.unique(np.r_[np.flatnonzero(chosen[:,0]==0)[:3],np.flatnonzero(chosen[:,1]==0)[:3]])
    verified = labels(ds,trial)
    tested = [replay(i) for i in trial]
    print("passed geometry and official seven-metric probe", len(tested))
    if probe:
        return
    gt, command = [], []
    for i, tok in enumerate(ds.tokens):
        key, history, target = ds.record(i)
        assert key == tok
        gt.append(target)
        command.append(history[-1]["driving_command"])
    gt, command = np.array(gt,dtype="f"), np.array(command,dtype="f")
    assert gt.shape == (N,8,3) and command.shape == (N,4) and np.isfinite(command).all()
    ade = np.linalg.norm(v["poses"][...,:2]-gt[:,None,:,:2],axis=-1).mean(2)
    np.testing.assert_allclose(ade, v["ade"], atol=2e-5, rtol=1e-6)
    print("verified GT, commands", command.sum(0))
    verified = labels(ds,ids)
    print("verified labels",len(ids))
    ds.db.close()
    gc.collect()
    gc.freeze()
    with mp.get_context("fork").Pool(workers) as pool:
        events = pool.map(replay, ids, chunksize=4)
    assert not torch.cuda.is_initialized()
    eq([r["index"] for r in events], ids)
    csv_out("events.csv",events)
    np.savez(OUT/"context.npz", tokens=v["tokens"], logs=[r["log"] for r in rows],
             gt_traj=gt, command=command)
    save("assets.json",dict(root=str(ROOT),geometry=geo,official=info,
         prec="FP32 TF32", seed=cfg["seed"], metric_index=cfg["metric_index"], index=cfg["index"],
         source={str(p):digest(p) for p in [CONFIG,Path(__file__),Path(__file__).with_name("common.py"),
            Path(v4.__file__), Path(api.__file__),Path("env/e2e/v4_val.py"),
            Path("env/navsim/eval_all64_pdms.py"), Path(heads.__path__[0])/"physical_potential_losses.py",
            Path(cfg["metric_index"]),Path(cfg["cache"])/"release.json",Path(cfg["road_cache"])/"manifest.json"]},
         context=digest(OUT/"context.npz"),events=digest(OUT/"events.csv"),
         matched_labels=len(events),matched_official=len(events),ade_max_abs=float(abs(ade-v["ade"]).max()),
         command_counts=command.sum(0).tolist(), replay_knot_max_abs=max(r["cpu_knot_max_abs"] for r in events)))
    print("paired replay passed",len(events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.probe,args.workers)
