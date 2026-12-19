"""Recovery history packages. Plan from metadata only unless explicitly applying."""

import argparse
import pickle
import re
import tarfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from env.oss_archive import download

from .cache import CACHE, ROOT, build, road, target, train_logs
from .review import risk

OSS = Path("/mnt/oss/userdata/yjy/DirectE2E/simscale")
INDEX = ROOT / "manifests"
PREFIX = "simscale_recovery_v1.0-0_sensor_blobs_hist"
BASE = "https://www.modelscope.cn/datasets/OpenDriveLab/SimScale/resolve/master/"
META_SHA = "0d851618dbf9b647a1d637a1bea956210b703eef497b60b2c21d4bb8b70d192d"


def verified(path, digest):
    if road.sha(path) != digest:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def archive(info, resume=False):
    return download(
        BASE + info["Path"], OSS / info["Name"], info["Size"], info["Sha256"], workers=1, resume=resume
    )


def sources():
    source = verified(
        INDEX / "packages.json", "ace69552710c19b025359452526f59e6b105357304594a27e2ebe0b2a06e2222"
    )
    return {r["Name"]: r for r in road.read(source)["Data"]["Files"]}


def selection(numbers, apply):
    hist = road.read(
        verified(INDEX / "hist.json", "37e3cd416c36fc5aeba7a71f9f1a141d493939e664df0240e4322caf2b42a406")
    )
    packages = sources()
    wanted, chosen, upstream = {}, {}, {}
    for i in numbers:
        key = f"{PREFIX}_{i}"
        upstream[i] = packages[key + ".tar.gz"]
        if Path(upstream[i]["Path"]).name != key + ".tar.gz" or not re.fullmatch(
            "[a-f0-9]{64}", upstream[i]["Sha256"]
        ):
            raise ValueError(key)
        chosen[i] = {}
        for scene in hist[key]:
            if scene in wanted:
                raise ValueError("Repeated scene")
            wanted[scene] = i
    metadata = verified(OSS / "simscale_recovery_v1.0-0_meta_datas.tar.gz", META_SHA)
    excluded = Counter()
    with tarfile.open(metadata, "r|gz", bufsize=4 << 20) as src:
        for m in src:
            if not m.isfile() or not m.name.endswith(".pkl"):
                continue
            log, sep, scene = Path(m.name).stem.rpartition("-")  # ...-TOKEN-000
            log, token = log.rsplit("-", 1)
            key = token + sep + scene
            i = wanted.pop(key, None)
            if i is None:
                continue
            if log not in train_logs():
                excluded[i] += 1
                continue
            chosen[i][key] = (log, src.extractfile(m).read() if apply else None)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"{len(wanted)} scenes missing metadata")
    for i in numbers:
        print(
            i,
            upstream[i]["Size"],
            upstream[i]["Sha256"],
            "train",
            len(chosen[i]),
            "excluded",
            excluded[i],
        )
    print("train", sum(map(len, chosen.values())), "bytes", sum(v["Size"] for v in upstream.values()))
    return chosen, upstream


def pack(i, selected, info, src):
    name = f"recovery0-hist-{i:03d}"
    manifest = INDEX / (name + ".json")
    dest = ROOT / "shards" / (name + ".zip")
    if manifest.exists():
        saved = road.read(manifest)
        verified(dest, saved["sha256"])
        if saved["upstream"] != info or {r["id"] for r in saved["records"]} != set(selected):
            raise ValueError(f"Existing package changed: {name}")
        return name
    stage = dest.with_suffix(".zip.part")
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    pending = set()
    with zipfile.ZipFile(stage, "x", allowZip64=True) as z:
        for scene, (log, raw) in selected.items():
            seq = pickle.loads(raw)
            if len(seq) != 12 or any(
                f["log_name"] != f"{log}-{scene}" or f["scene_token"] != scene for f in seq
            ):
                raise ValueError(scene)
            z.writestr(f"meta_datas/{log}-{scene}.pkl", raw)
            for f in seq[:4]:
                for cam in f["cams"].values():
                    path = cam["data_path"]
                    if not path.startswith(scene + "/") or ".." in Path(path).parts:
                        raise ValueError(path)
                    pending.add(path)
            rows.append(
                dict(
                    id=scene,
                    source_log=log,
                    render_risk=True,
                    render_review=risk(scene),
                    token=seq[3]["token"],
                    target=target(seq).tolist(),
                )
            )
        if len(pending) != 32 * len(rows):
            raise ValueError("Missing or duplicate image references")
        with tarfile.open(src, "r|gz", bufsize=4 << 20) as t:
            for member in t:
                path = member.name.partition("/sensor_blobs_hist/")[2]
                if path in pending and member.isfile():
                    z.writestr("sensor_blobs/" + path, t.extractfile(member).read())
                    pending.remove(path)
        if pending:
            raise ValueError(f"{len(pending)} missing images")
    with zipfile.ZipFile(stage) as z:
        if z.testzip() is not None:
            raise ValueError("CRC failed")
    stage.rename(dest)
    road.save(manifest, dict(records=rows, sha256=road.sha(dest), upstream=info, meta_sha256=META_SHA))
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packages", nargs="+", type=int, choices=range(45))
    p.add_argument("--apply", action="store_true", help="Download, repack train only and build sidecars")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an interrupted OSS prefix after checking the writer exited",
    )
    args = p.parse_args()
    if len(set(args.packages)) != len(args.packages):
        p.error("Duplicate package")
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = sources()
        downloads = (
            {i: pool.submit(archive, files[f"{PREFIX}_{i}.tar.gz"], args.resume) for i in args.packages}
            if args.apply
            else {}
        )
        selected, info = selection(args.packages, args.apply)
        for number, job in downloads.items():
            shard = pack(number, selected.pop(number), info[number], job.result())
            if not (CACHE / shard / "identity.json").exists():
                build(shard)
