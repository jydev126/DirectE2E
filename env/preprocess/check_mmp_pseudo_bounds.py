"""Scan existing pseudo GT only; invalidate outside-rectangle entries if any."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from mmdet3d.models.fbbev.planner_head.mmp_geometry import body_circles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('work_dirs/fb_mmp/cache'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); torch.set_num_threads(4); start = time.monotonic()
    path = a.cache/'train_pseudo_gt.pt'
    sha = lambda: hashlib.sha256(path.read_bytes()).hexdigest()
    before = sha(); data = torch.load(path, map_location='cpu', weights_only=False)
    old = data['pseudo_valid'].clone(); selected = data['pseudo_trajs'][old]
    centers, _ = body_circles(selected)
    outside = ((centers[..., 0] < -19.875) | (centers[..., 0] > 51.875)
               | (centers[..., 1] < -35.875) | (centers[..., 1] > 35.875)).any((-1, -2))
    count = int(outside.sum())
    if count:
        data['pseudo_valid'][old] = ~outside
        tmp = path.with_suffix('.tmp'); torch.save(data, tmp); tmp.replace(path)
    result = dict(valid_before=int(old.sum()), removed_entries=count,
                  removed_frames=int((old & ~data['pseudo_valid']).any(-1).sum()),
                  valid_after=int(data['pseudo_valid'].sum()), sha256_before=before, sha256_after=sha(),
                  cache_unchanged=count == 0, seconds=time.monotonic()-start)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result))


if __name__ == '__main__': main()
