"""Read the official LFS index and stream selected archives directly to OSS."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from env.oss_archive import download

OSS = Path("/mnt/oss/userdata/yjy/DirectE2E/alpasim")
HOT = Path("data/alpasim")
REPO = "OpenDriveLab/AlpasimChallenge2026_nuplan_track"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(base, row, resume=False):
    name, size, digest = row["path"], row["size"], row["lfs"]["oid"]
    if not re.fullmatch(
        r"(MTGS_asset/navtest/(configs|assets/part\d{3})|trajdata_cache/nuplan_test)\.tar\.gz", name
    ):
        raise ValueError(name)
    return download(
        f"{base}/datasets/{REPO}/resolve/main/{name}",
        OSS / name,
        size,
        digest,
        workers=3,
        chunk=32 << 20,
        resume=resume,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base",
        choices=["https://hf-mirror.com", "https://huggingface.co"],
        default="https://hf-mirror.com",
    )
    p.add_argument(
        "--fetch",
        nargs="+",
        choices=["configs", "nuplan_test", "all"] + [f"part{i:03}" for i in range(1, 16)],
        default=[],
    )
    p.add_argument("--resume", action="store_true", help="Only after previous OSS writer exited")
    args = p.parse_args()
    rows = []
    for sub in ("MTGS_asset/navtest", "MTGS_asset/navtest/assets", "trajdata_cache"):
        url = f"{args.base}/api/datasets/{REPO}/tree/main/{sub}"
        rows.extend(
            r
            for r in json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "2", url]))
            if r["type"] == "file"
        )
    index = {Path(r["path"]).name.removesuffix(".tar.gz"): r for r in rows}
    if len(index) != 17 or not all(r.get("lfs", {}).get("size") == r["size"] for r in rows):
        raise ValueError("Dataset layout changed")
    dest = HOT / "manifests/archives.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()) != index:
        raise ValueError("Upstream index changed")
    dest.write_text(json.dumps(index, indent=2) + "\n")
    print(len(index), sum(r["size"] for r in rows), sha(dest))
    for key in sorted(index) if "all" in args.fetch else args.fetch:
        fetch(args.base, index[key], args.resume)


if __name__ == "__main__":
    main()
