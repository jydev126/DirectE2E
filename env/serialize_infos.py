"""Create read-only indexed per-sample pickle data to avoid dataset COW growth.
Record bytes originate from the already-verified official BEV-Planner infos.
"""
from pathlib import Path
import argparse, gc, mmap, os, pickle, time
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("--expected-count",type=int)
    args=ap.parse_args()
    src=args.source.resolve()
    blob=src.with_suffix(".records")
    index=src.with_suffix(".record_index.npz")
    assert src.is_file()
    t=time.monotonic()
    gc.disable()
    with src.open("rb") as f:
        data=pickle.loads(f.read())
    infos=data["infos"]
    n=len(infos)
    assert n>0
    if args.expected_count is not None:
        assert n==args.expected_count
    print("Loaded",n,"infos in",round(time.monotonic()-t,2),"s",flush=True)
    offsets=np.zeros(n+1,dtype=np.int64)
    starts=np.empty(n,dtype=bool)
    tokens=np.empty(n,dtype="U32")
    tmp=blob.with_suffix(".records.tmp")
    buf=bytearray()
    with tmp.open("wb",buffering=4*1024*1024) as f:
        for i,info in enumerate(infos):
            payload=pickle.dumps(info,protocol=pickle.HIGHEST_PROTOCOL)
            offsets[i+1]=offsets[i]+len(payload)
            starts[i]=not bool(info["prev"])
            tokens[i]=info["token"]
            buf.extend(payload)
            if len(buf)>=16*1024*1024:
                f.write(buf)
                buf.clear()
            if (i+1)%5000==0:
                print("Serialized",i+1,"/",n,round(time.monotonic()-t,1),"s",flush=True)
        if buf:
            f.write(buf)
    assert tmp.stat().st_size==offsets[-1]
    assert starts[0] and len(set(tokens))==n
    # Check representative round trips including scene boundaries and last sample.
    with tmp.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        for i in set([0,1,n-1,*range(0,n,251)]):
            reread=pickle.loads(mm[int(offsets[i]):int(offsets[i+1])])
            assert reread["token"]==infos[i]["token"]
            assert reread["scene_token"]==infos[i]["scene_token"]
            np.testing.assert_array_equal(reread["gt_ego_fut_trajs"],infos[i]["gt_ego_fut_trajs"])
            np.testing.assert_array_equal(reread["gt_ego_fut_masks"],infos[i]["gt_ego_fut_masks"])
    os.replace(tmp,blob)
    idx_tmp=index.with_suffix(".npz.tmp")
    with idx_tmp.open("wb") as f:
        np.savez(f,offsets=offsets,starts=starts,tokens=tokens,version=data["metadata"]["version"])
    os.replace(idx_tmp,index)
    print("Indexed infos ready:",blob,blob.stat().st_size,"bytes",n,"samples",int(starts.sum()),"scenes",
          "elapsed",round(time.monotonic()-t,1),"s",flush=True)

if __name__=="__main__":
    main()
