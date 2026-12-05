"""Scene-disjoint evaluation of the actual BEV-Planner checkpoint.

Use the upstream test pipeline and planner's native metric_dict; serialize
one compact row per val token. No model-specific metric is changed.
"""
from pathlib import Path
import argparse, functools, json, os, time, sys
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from torch.utils.data import DataLoader, Subset
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT
sys.path.insert(0, str(ROOT / "env"))
from runtime import load_config, resolve, atomic_json

def jsonify(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,dict):
        return {k:jsonify(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonify(v) for v in value]
    return value

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=resolve,required=True)
    ap.add_argument("--cfg-options",nargs="+",default=[])
    ap.add_argument("--checkpoint",type=resolve,required=True)
    ap.add_argument("--out",type=resolve,required=True)
    ap.add_argument("--rank",type=int,default=0)
    ap.add_argument("--world-size",type=int,default=1)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    if not 0 <= args.rank < args.world_size or args.workers < 0 or args.limit < 0:
        ap.error("Invalid rank, world size, workers or limit")
    os.chdir(REPO)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    cfg=load_config(args.config,args.cfg_options)
    vcfg=cfg.data.test.copy()
    vcfg["test_mode"]=True
    ds=build_dataset(vcfg)
    groups=np.unique(ds.flag)
    assert len(ds)>0 and len(groups)>=args.world_size
    # Each exact full scene goes to only one rank; never pad, duplicate, or
    # split its history. Rank assignment does not change global sample index.
    group_ids=groups[args.rank::args.world_size]
    indexes=np.flatnonzero(np.isin(ds.flag,group_ids)).tolist()
    if args.limit:
        indexes=indexes[:args.limit]
    assert indexes
    dl=DataLoader(Subset(ds,indexes),batch_size=1,shuffle=False,
                  num_workers=args.workers,pin_memory=False,
                  collate_fn=functools.partial(collate,samples_per_gpu=1))
    model=build_model(cfg.model,train_cfg=cfg.get("train_cfg"),test_cfg=cfg.get("test_cfg"))
    cp=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    state={k.removeprefix("module."):v for k,v in cp["state_dict"].items()}
    model.load_state_dict(state,strict=True)
    print("Strict loaded",args.checkpoint,"tensors",len(state),
          "step",cp.get("iter",cp.get("meta",{}).get("iter")),flush=True)
    del cp,state
    # Capture the exact training loss on the evaluation-mode predictions, using
    # the real head's masked, command-weighted regression objective. Do not
    # toggle train mode, recompute the forward pass, or alter any predictions.
    head=model.planner_head
    original_get_bboxes=head.get_bboxes
    def get_bboxes_with_loss(preds_dicts, img_metas, **kwargs):
        loss=head.loss(preds_plan_dicts=preds_dicts, img_metas=img_metas,
                       gt_ego_fut_trajs=kwargs["gt_ego_fut_trajs"],
                       gt_ego_fut_cmd=kwargs["gt_ego_fut_cmd"],
                       gt_ego_fut_masks=kwargs["gt_ego_fut_masks"])["loss_plan_reg"]
        value=float(loss.detach().cpu())
        assert np.isfinite(value), value
        result=original_get_bboxes(preds_dicts,img_metas,**kwargs)
        assert len(result)==1
        result[0]["val_loss_plan_reg"]=value
        return result
    head.get_bboxes=get_bboxes_with_loss
    model=MMDataParallel(model.cuda(),device_ids=[0])
    model.eval()
    args.out.mkdir(parents=True,exist_ok=True)
    dest=args.out/f"rank{args.rank}.jsonl"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite predictions: {dest}")
    metadata = dict(dataset_frames=len(ds), dataset_scenes=len(groups), rank=args.rank,
                    world_size=args.world_size, limit=args.limit, expected=[])
    for idx in indexes:
        info=ds.data_infos[idx]
        metadata["expected"].append(dict(index=idx, token=info["token"], scene_token=info["scene_token"],
                                         valid_mask=jsonify(np.asarray(info["gt_ego_fut_masks"])[:6])))
    atomic_json(args.out/f"rank{args.rank}.meta.json",metadata)
    tmp=dest.with_suffix(".jsonl.tmp")
    seen=set()
    t=time.monotonic()
    with tmp.open("w",buffering=1) as f, torch.no_grad():
        for count,data in enumerate(dl,1):
            output=model(return_loss=False,rescale=True,**data)[0]["pred_ego_traj"]
            idx=int(output["index"])
            assert idx==indexes[count-1] and idx not in seen
            info=ds.data_infos[idx]
            metric=jsonify(output["metric_dict"])
            pred=np.asarray(jsonify(output["pred_ego_fut_trajs"]),dtype=float).reshape(6,2)
            gt=np.asarray(jsonify(output["gt_ego_fut_trajs"]),dtype=float).reshape(6,2)
            gpos=np.asarray(jsonify(output["ego_trajs_in_global"]),dtype=float).reshape(7,2)
            assert np.isfinite(pred).all() and np.isfinite(gt).all() and np.isfinite(gpos).all()
            row=dict(index=idx,token=info["token"],scene_token=info["scene_token"],
                     scene=info["scene_name"],location=info["map_location"],
                     timestamp=info["timestamp"],start_of_scene=not bool(info["prev"]),
                     command=int(np.argmax(jsonify(output["gt_ego_fut_cmd"]))),
                     valid_mask=jsonify(np.asarray(info["gt_ego_fut_masks"])[:6]),
                     ego_speed=float(info["gt_ego_lcf_feat"][7]),
                     pred=pred.tolist(),gt=gt.tolist(),pred_global=gpos.tolist(),metrics=metric,
                     val_loss_plan_reg=output["val_loss_plan_reg"])
            assert bool(metric["fut_valid_flag"])==all(row["valid_mask"])
            f.write(json.dumps(row,allow_nan=False)+"\n")
            seen.add(idx)
            if count==1 or count%50==0 or count==len(indexes):
                print(f"rank {args.rank}: {count}/{len(indexes)}, elapsed {time.monotonic()-t:.1f}s",flush=True)
    assert len(seen)==len(indexes)
    os.replace(tmp,dest)
    print("PASS",args.rank,len(seen),flush=True)

if __name__=="__main__":
    main()
