"""Extract only selected scene directories from verified NuPlan archives."""

import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path

import yaml

from .assets import HOT, OSS, sha

INDEX = HOT / "manifests"
PILOT = INDEX / "pilot.json"


def official():
    root = Path(os.environ["ALPASIM_REPO"])
    path = root / "src/wizard/configs/nuplan_scenes/navtest_full.yaml"
    return yaml.safe_load(path.read_text())["scenes"]["scene_ids"]


def extract(key, scenes):
    info = json.loads((INDEX / "archives.json").read_text())[key]
    src = OSS / info["path"]
    digest = info["lfs"]["oid"]
    if src.stat().st_size != info["size"] or sha(src) != digest:
        raise ValueError(src)
    records = {}
    found = set()
    with tarfile.open(src, "r|gz", bufsize=2 << 20) as archive:
        for m in archive:
            if m.isdir():
                continue
            path = Path(m.name)
            parts = path.parts
            if not m.isfile() or path.is_absolute() or ".." in parts:
                raise ValueError(m.name)
            if key == "nuplan_test":
                if parts[0] != key:
                    raise ValueError(path)
                if parts[1] in scenes:
                    found.add(parts[1])
                elif parts[1] != "maps" and parts[1] != "scenes_list.dill":
                    continue
            elif key == "configs":
                if parts[:2] != ("navtest", "configs") or path.stem not in scenes:
                    continue
                found.add(path.stem)
            else:
                if parts[:2] != ("navtest", "assets") or parts[2] not in scenes:
                    continue
                found.add(parts[2])
            dest = HOT / path
            if not dest.resolve().is_relative_to(HOT.resolve()) or m.name in records:
                raise ValueError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            stage = dest.with_suffix(dest.suffix + ".part")
            with stage.open("xb") as stream:
                shutil.copyfileobj(archive.extractfile(m), stream, length=4 << 20)
            fingerprint = sha(stage)
            if stage.stat().st_size != m.size or (dest.exists() and sha(dest) != fingerprint):
                raise ValueError(dest)
            stage.replace(dest)
            records[m.name] = dict(size=m.size, sha256=fingerprint)
    if found != set(scenes):
        raise ValueError(f"{key} missing {set(scenes) - found}")
    print(key, len(found), len(records), sum(v["size"] for v in records.values()), flush=True)
    return dict(archive_sha256=digest, files=records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["cache", "assets"])
    opt = p.parse_args()
    pilot = json.loads(PILOT.read_text()) if PILOT.exists() else dict(scenes=official()[:6])
    assert len(set(pilot["scenes"])) == 6 and set(pilot["scenes"]) <= set(official())
    for key in ["configs", "nuplan_test"] if opt.stage == "cache" else ["part001"]:
        pilot[key] = extract(key, pilot["scenes"])
    tmp = PILOT.with_suffix(".tmp")
    tmp.write_text(json.dumps(pilot, indent=2) + "\n")
    tmp.replace(PILOT)
    print(sha(PILOT), pilot["scenes"])


if __name__ == "__main__":
    main()
