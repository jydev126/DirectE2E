"""Check which NC=0, y_C=1 cases are recovered by changing only target coverage."""
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from common import CONFIG, OUT, ROOT, csv_out, digest, eq, read
from prepare import geom, v4
from env.navsim.data import Scene, SceneFilter, SceneLoader, SensorConfig, split_config


def rotation(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def order(frame):
    ann = frame["anns"]
    b = np.asarray(ann["gt_boxes"])
    ok = np.isfinite(b).all(-1) & (b[:,3:6]>0).all(-1)
    idx = np.argsort(np.linalg.norm(b[:,:2],axis=-1),kind="stable")
    return [ann["track_tokens"][i] for i in idx if ok[i]]


def audit(row, frames, poses, cache, idx):
    current = order(frames[3])
    tokens = list(dict.fromkeys(current+[t for f in frames[4:12] for t in order(f)]))
    count = max(32,len(tokens))
    boxes = np.zeros((count,8,5),"f")
    valid = np.zeros((count,8),bool)
    origin = Scene._build_ego_status(frames[3]).ego_pose
    for t, frame in enumerate(frames[4:12]):
        pose = Scene._build_ego_status(frame).ego_pose
        ann = frame["anns"]
        for token in order(frame):
            k = tokens.index(token)
            b = np.asarray(ann["gt_boxes"][list(ann["track_tokens"]).index(token)])
            xy = (b[:2] @ rotation(pose[2]).T+pose[:2]-origin[:2]) @ rotation(origin[2])
            yaw = b[6]+pose[2]-origin[2]
            boxes[k,t] = [*xy,b[3],b[4],np.arctan2(np.sin(yaw),np.cos(yaw))]
            valid[k,t] = True
    n = min(32,len(current))
    eq(valid[:n],cache["future_valid"][idx,:n])
    eq(boxes[:n],cache["future_boxes"][idx,:n])
    assert not cache["future_valid"][idx,n:].any()
    labels = dict(future_valid=torch.from_numpy(valid[None]),future_boxes=torch.from_numpy(boxes[None]))
    col,_,ok = v4.vehicle_distance(torch.from_numpy(poses[None,None]),labels,True)
    contact = ((col<0)&ok.unsqueeze(-2)).any(-2)[0,0].numpy()
    assert not contact[:,:n].any()
    culpable = row["tracked_fault_ids"].split()
    ranks = [(current.index(t)+1 if t in current else 0) for t in culpable]
    hits = [tokens[j] for j in np.where(contact.any(0))[0]]
    return dict(token=row["token"], winner=row["winner"], dense=row["open_agent_hit"],
                at_knots=row["sparse_agent_hit"], current_count=len(current),
                tracked_fault_ids=row["tracked_fault_ids"], ranks=" ".join(map(str,ranks)),
                same_in32=int(any(0 < k <=32 for k in ranks)),
                beyond32=int(contact[:,n:len(current)].any()), new_id=int(contact[:,len(current):].any()),
                any_hit=int(bool(hits)), same_hit=int(bool(set(hits)&set(culpable))), hit_ids=" ".join(hits))


if __name__ == "__main__":
    geom.no_device()
    cfg = read(CONFIG)
    assets = read(OUT/"assets.json")
    assert digest(OUT/"events.csv") == assets["events"]
    assert digest(ROOT/"candidates.npz") == assets["official"]["candidates_sha256"]
    cache = Path(cfg["cache"])
    indices = {k:i for i,k in enumerate(read(cache/"identity.json")["tokens"])}
    arrays = {k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("future_boxes","future_valid")}
    spec,split = split_config()
    data = defaultdict(list)
    with (OUT/"events.csv").open() as f:
        for row in csv.DictReader(f):
            if float(row["NC"])==0 and int(row["train_C"]):
                data[row["log"]].append(row)
    with np.load(ROOT/"candidates.npz") as a:
        poses = a["poses"]
        tokens = a["tokens"]
    result = []
    for log,group in data.items():
        assert split[log] == "val"
        loader = SceneLoader(Path(os.environ["OPENSCENE_DATA_ROOT"])/"navsim_logs/trainval",None,
                             SceneFilter(**dict(spec,log_names=[log])),SensorConfig.build_no_sensors())
        for row in group:
            token = row["token"]
            assert tokens[int(row["index"])] == token
            p = poses[int(row["index"]),int(row["winner"])]
            result.append(audit(row,loader.scene_frames_dicts[token],p,arrays,indices[token]))
    geom.no_device()
    csv_out("targets.csv",result)
    print(len(result),{k:sum(r[k] for r in result) for k in ("same_in32","beyond32","new_id","any_hit","same_hit")})
