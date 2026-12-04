"""Full nuScenes diagnostic metrics, including a declared 3s PDMS adaptation.

Official BEV-Planner metrics are aggregated unmodified from its native
metric_dict. PDMS_3s below is NOT NAVSIM navtest or DriveArena's published
score: it evaluates the 3s trajectory directly on nuScenes logged actors.
"""
from pathlib import Path
import argparse, collections, csv, gc, json, math, pickle, time, sys
import numpy as np
from pyquaternion import Quaternion
from scipy.interpolate import CubicSpline
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
from nuscenes.map_expansion.map_api import NuScenesMap

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "env"))
from runtime import load_config, resolve
DATA=None
DT=.1
GRID=np.arange(31)*DT
KEYS=np.arange(7)*.5
LENGTH,WIDTH=4.084,1.85
# Match the ego reference/footprint shift in upstream metric_stp3.py.
OFFSET=.5+.985793
LABELS=("car","truck","construction_vehicle","bus","trailer","barrier","motorcycle","bicycle","pedestrian","traffic_cone")

def wrap(x): return (x+np.pi)%(2*np.pi)-np.pi

def rectangle(center,yaw,length=LENGTH,width=WIDTH,offset=OFFSET):
    forward=np.array([np.cos(yaw),np.sin(yaw)])
    lateral=np.array([-np.sin(yaw),np.cos(yaw)])
    return np.asarray(center)+offset*forward+np.array([
        length/2*forward+width/2*lateral,length/2*forward-width/2*lateral,
        -length/2*forward-width/2*lateral,-length/2*forward+width/2*lateral])

def intersects(center,yaw,boxes):
    """Oriented-rectangle SAT; boxes = x,y,length,width,yaw,vx,vy."""
    if len(boxes)==0: return False
    f=np.array([np.cos(yaw),np.sin(yaw)]); l=np.array([-f[1],f[0]])
    c=np.asarray(center)+OFFSET*f
    af=np.stack([np.cos(boxes[:,4]),np.sin(boxes[:,4])],1)
    al=np.stack([-af[:,1],af[:,0]],1)
    d=boxes[:,:2]-c
    c1=np.abs(af@f); s1=np.abs(af@l)
    limit_f=LENGTH/2+boxes[:,2]/2*c1+boxes[:,3]/2*s1
    limit_l=WIDTH/2+boxes[:,2]/2*s1+boxes[:,3]/2*c1
    limit_af=boxes[:,2]/2+LENGTH/2*c1+WIDTH/2*s1
    limit_al=boxes[:,3]/2+LENGTH/2*s1+WIDTH/2*c1
    return bool(np.any((np.abs(d@f)<=limit_f)&(np.abs(d@l)<=limit_l)&
                       (np.abs(np.sum(d*af,axis=1))<=limit_af)&
                       (np.abs(np.sum(d*al,axis=1))<=limit_al)))

def box_dict(info):
    ann=info["ann_infos"]
    boxes=np.asarray(ann["gt_boxes_3d_in_global"],dtype=float).reshape(-1,9)
    ids=np.asarray(info["instance_inds"])[np.asarray(info["valid_flag"],dtype=bool)]
    assert len(ids)==len(boxes)
    return {int(i):np.nan_to_num(b[[0,1,3,4,6,7,8]],nan=0.) for i,b in zip(ids,boxes)}

def actors_at(frames,t):
    aidx=min(int(np.floor(t/.5+1e-8)),6)
    a=frames[aidx]
    if aidx==6 or abs(t-.5*aidx)<1e-8:
        return np.asarray(list(a.values()),dtype=float).reshape(-1,7)
    b=frames[aidx+1]
    u=(t-.5*aidx)/.5
    result=[]
    # The nearest annotated frame determines presence; common instances are interpolated.
    near=a if u<.5 else b
    for key,v in near.items():
        if key in a and key in b:
            v=(1-u)*a[key]+u*b[key]
            v[4]=a[key][4]+u*wrap(b[key][4]-a[key][4])
        else:
            v=v.copy()
            v[:2]+=v[5:7]*(t-(aidx if u<.5 else aidx+1)*.5)
        result.append(v)
    return np.asarray(result,dtype=float).reshape(-1,7)

def trajectory_states(path,initial_yaw):
    curve=CubicSpline(KEYS,np.asarray(path),axis=0,bc_type="natural")
    pos=curve(GRID)
    vel=curve(GRID,1)
    acc=curve(GRID,2)
    jerk=curve(GRID,3)
    yaw=np.zeros(len(GRID)); last=initial_yaw
    for i,v in enumerate(vel):
        if np.linalg.norm(v)>=.2: last=float(np.arctan2(v[1],v[0]))
        yaw[i]=last
    yaw=np.unwrap(yaw)
    return pos,vel,acc,jerk,yaw

def comfort(vel,acc,jerk,yaw):
    f=np.stack([np.cos(yaw),np.sin(yaw)],1)
    l=np.stack([-f[:,1],f[:,0]],1)
    lon=np.sum(acc*f,axis=1); lat=np.sum(acc*l,axis=1)
    lon_jerk=np.gradient(lon,DT)
    yr=np.gradient(yaw,DT); ya=np.gradient(yr,DT)
    values=dict(max_jerk=float(np.linalg.norm(jerk,axis=1).max()),
                max_lat_acc=float(np.abs(lat).max()),max_lon_acc=float(lon.max()),
                min_lon_acc=float(lon.min()),max_lon_jerk=float(np.abs(lon_jerk).max()),
                max_yaw_rate=float(np.abs(yr).max()),max_yaw_acc=float(np.abs(ya).max()))
    ok=(values["max_jerk"]<8.37 and values["max_lat_acc"]<4.89 and
        values["max_lon_acc"]<2.40 and values["min_lon_acc"]>-4.05 and
        values["max_lon_jerk"]<4.13 and values["max_yaw_rate"]<.95 and
        values["max_yaw_acc"]<1.93)
    return float(ok),values

def pdm3(path,gt,initial_yaw,actors,drive):
    pos,vel,acc,jerk,yaw=trajectory_states(path,initial_yaw)
    nc,dac,ttc=1.,1.,1.
    endpoint=[]
    for i,(p,v,h,boxes) in enumerate(zip(pos,vel,yaw,actors)):
        # cull far agents for speed; 60 m horizon is conservative for 1 s TTC.
        near=boxes[np.linalg.norm(boxes[:,:2]-p,axis=1)<60.] if len(boxes) else boxes
        collision=intersects(p,h,near)
        if collision: nc=0.
        if i in (10,20,30): endpoint.append(float(collision))
        if dac and not drive.covers(Polygon(rectangle(p,h))): dac=0.
        if ttc and np.linalg.norm(v)>.005:
            for dt in (.2,.4,.6,.8,1.):
                proj=near.copy()
                proj[:,:2]+=proj[:,5:7]*dt
                if intersects(p+v*dt,h,proj):
                    ttc=0.; break
    ref=LineString(gt)
    ep=1. if ref.length<=5. else float(np.clip(ref.project(Point(path[-1]))/ref.length,0.,1.))
    c,diag=comfort(vel,acc,jerk,yaw)
    return dict(NC=nc,DAC=dac,EP=ep,TTC=ttc,C=c,
                PDMS3=nc*dac*(5*ep+5*ttc+2*c)/12,
                endpoint_geometry_collision=endpoint,**diag)

def map_index():
    result={}
    for name in ("boston-seaport","singapore-hollandvillage","singapore-onenorth","singapore-queenstown"):
        m=NuScenesMap(dataroot=str(DATA),map_name=name)
        tokens={t for r in m.drivable_area for t in r["polygon_tokens"]}
        drive=prep(unary_union([m.extract_polygon(t) for t in tokens]))
        inter=[m.extract_polygon(r["polygon_token"]) for r in m.road_segment if r.get("is_intersection")]
        result[name]=(drive,prep(unary_union(inter)))
    return result

def gather_rows(folder, preflight=False):
    rows=[]
    for p in sorted(folder.glob("rank*.jsonl")):
        with p.open() as f:
            rows.extend(json.loads(line) for line in f)
    rows.sort(key=lambda r:r["index"])
    assert rows and len({r["index"] for r in rows})==len(rows)
    assert len({r["token"] for r in rows})==len(rows)
    return rows

def summarize(rows):
    valid=[r for r in rows if r["metrics"]["fut_valid_flag"]]
    if not valid: return None
    a=lambda k: float(np.mean([r["metrics"][k] for r in valid]))
    result={"n":len(valid),"all_frames":len(rows)}
    for h in (1,2,3):
        result[f"L2_{h}s"]=a(f"plan_L2_{h}s")
        result[f"CR_{h}s"]=100*a(f"plan_obj_box_col_{h}s")
        result[f"CCR_{h}s"]=100*a(f"plan_obj_box_col_plus_{h}s")
        result[f"endpoint_L2_{h}s"]=float(np.mean([np.linalg.norm(np.asarray(r["pred"])[2*h-1]-np.asarray(r["gt"])[2*h-1]) for r in valid]))
        result[f"endpoint_geometry_CR_{h}s"]=100*float(np.mean([r["pdm"]["endpoint_geometry_collision"][h-1] for r in valid]))
    for m in ("L2","CR","CCR","endpoint_L2","endpoint_geometry_CR"):
        result[m+"_avg"]=float(np.mean([result[f"{m}_{h}s"] for h in (1,2,3)]))
    for m in ("NC","DAC","EP","TTC","C","PDMS3"):
        result[m]=100*float(np.mean([r["pdm"][m] for r in valid]))
        result["GT_"+m]=100*float(np.mean([r["pdm_gt"][m] for r in valid]))
    result["FDE90_3s"]=float(np.percentile([np.linalg.norm(np.asarray(r["pred"])[-1]-np.asarray(r["gt"])[-1]) for r in valid],90))
    return result

def main():
    global DATA
    ap=argparse.ArgumentParser()
    ap.add_argument("predictions",type=resolve)
    ap.add_argument("--config",type=resolve,required=True)
    ap.add_argument("--cfg-options",nargs="+",default=[])
    ap.add_argument("--preflight",action="store_true")
    args=ap.parse_args()
    import os
    os.chdir(ROOT)
    cfg=load_config(args.config,args.cfg_options)
    DATA=Path(cfg.data.test.data_root).resolve()
    rows=gather_rows(args.predictions,args.preflight)
    gc.disable()
    with Path(cfg.data.test.ann_file).open("rb") as f: infos=pickle.loads(f.read())["infos"]
    selected=[infos[r["index"]] for r in rows]
    assert all(r["token"]==i["token"] for r,i in zip(rows,selected))
    if not args.preflight:
        assert [r["index"] for r in rows]==list(range(len(infos)))
    valid=sum(r["metrics"]["fut_valid_flag"] for r in rows)
    assert valid==sum(bool(np.asarray(i["gt_ego_fut_masks"])[:6].all()) for i in selected)
    scenes={x["token"]:x for x in json.loads((DATA/"v1.0-trainval/scene.json").read_text())}
    maps=map_index()
    box_cache=[box_dict(i) for i in infos]
    groups=collections.defaultdict(list)
    t=time.monotonic()
    for row,info in zip(rows,selected):
        index=row["index"]
        if not row["metrics"]["fut_valid_flag"]: continue
        assert all(infos[index+k]["scene_token"]==info["scene_token"] for k in range(7))
        yaw=float(Quaternion(info["ego2global_rotation"]).yaw_pitch_roll[0])
        rot=Quaternion(info["ego2global_rotation"]).rotation_matrix[:2,:2]
        origin=np.asarray(info["ego2global_translation"][:2])
        gt=np.vstack([np.zeros((1,2)),np.asarray(row["gt"])])@rot.T+origin
        path=np.asarray(row["pred_global"])
        assert np.linalg.norm(path[0]-origin)<1e-2
        actors=[actors_at(box_cache[index:index+7],tt) for tt in GRID]
        drive,inter=maps[row["location"]]
        row["pdm"]=pdm3(path,gt,yaw,actors,drive)
        row["pdm_gt"]=pdm3(gt,gt,yaw,actors,drive)
        desc=scenes[info["scene_token"]]["description"].lower()
        speed=max(0.,float(row["ego_speed"]))
        dense=int(sum(np.linalg.norm(b[:2]-origin)<30 for b in box_cache[index].values()))
        gdelta=gt[-1]-gt[-2]
        turn=abs(wrap(float(np.arctan2(gdelta[1],gdelta[0]))-yaw))*180/np.pi if np.linalg.norm(gdelta)>.2 else 0.
        tags=["all","command:"+["right","left","straight"][row["command"]],
              "location:"+row["location"],"lighting:"+("night" if "night" in desc else "non-night"),
              "weather:"+("rain" if "rain" in desc or "wet" in desc else "other"),
              "speed:"+("stationary" if speed<.5 else "slow_0.5-5" if speed<5 else "medium_5-10" if speed<10 else "fast_10plus"),
              "traffic_30m:"+("low_0-5" if dense<=5 else "medium_6-15" if dense<=15 else "high_16plus"),
              "intersection:"+("yes" if inter.covers(Point(origin)) else "no"),
              "heading_change:"+("0-15deg" if turn<15 else "15-45deg" if turn<45 else "45plus_deg"),
              "scene:"+row["scene"]]
        if row["command"]!=2: tags.append("command:turn_all")
        row["tags"]=tags
        for tag in tags: groups[tag].append(row)
        if (len(groups["all"])%100)==0: print("Scored",len(groups["all"]),f"/{valid} elapsed",round(time.monotonic()-t,1),flush=True)
    if args.preflight:
        assert len(groups["all"])==valid
        assert all(0<=r["pdm"]["PDMS3"]<=1 for r in rows)
        print("PASS: selected samples, native and PDMS3 diagnostic metrics",flush=True)
        return
    overall=summarize(rows)
    result={k:summarize(v) for k,v in groups.items()}
    result["all"]=overall
    # Distinct UniAD-like all-token masked-zero endpoint L2 denominator.
    result["all"]["endpoint_L2_masked_all_frames"]={
        str(h):float(np.mean([np.linalg.norm(np.asarray(r["pred"])[2*h-1]-np.asarray(r["gt"])[2*h-1])*r["valid_mask"][2*h-1] for r in rows]))
        for h in (1,2,3)}
    result["all"]["endpoint_L2_masked_all_frames_avg"]=float(np.mean(list(result["all"]["endpoint_L2_masked_all_frames"].values())))
    with (args.predictions/"metrics.json").open("w") as f: json.dump(result,f,indent=2,allow_nan=False)
    cols=[k for k,v in overall.items() if isinstance(v,(float,int))]
    with (args.predictions/"scenario_metrics.csv").open("w") as f:
        wr=csv.writer(f); wr.writerow(["group",*cols])
        for tag,m in sorted(result.items()):
            wr.writerow([tag,*[m.get(k) for k in cols]])
    with (args.predictions/"scored_samples.jsonl").open("w") as f:
        for row in rows: f.write(json.dumps(row,allow_nan=False)+"\n")
    print("Complete metrics",json.dumps(overall,indent=2),flush=True)

if __name__=="__main__":
    main()
