"""Use completed full-train scene shards for a bounded real-data engineering smoke."""
from pathlib import Path
import pickle, argparse
from nuscenes.utils.splits import train

root = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--shards-dir',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--scenes',type=int,default=8)
args=parser.parse_args()
assert args.scenes>0
shards=args.shards_dir
out=args.out.parent
out.mkdir(parents=True, exist_ok=True)
infos = []
chosen = []
for p in sorted(shards.glob("*.pkl")):
    if p.stem not in train:
        continue
    with p.open("rb") as f:
        rows = pickle.load(f)
    assert rows and rows[0]["prev"] == "" and rows[-1]["next"] == ""
    infos.extend(rows)
    chosen.append(p.stem)
    if len(chosen) == args.scenes:
        break
assert len(chosen) == args.scenes, chosen
path = args.out
with path.open("wb") as f:
    pickle.dump(dict(infos=infos, metadata=dict(version="v1.0-trainval")), f)
print(path, len(infos), chosen)
