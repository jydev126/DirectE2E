"""Bounded parallel HTTP ranges, one sequential OSS writer and a full read-back."""

import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, dest, size, expected, workers=2, chunk=64 << 20, resume=False):
    dest = Path(dest)
    if (
        not dest.resolve().is_relative_to("/mnt/oss/userdata/yjy/DirectE2E")
        or not url.startswith("https://")
        or size <= 0
    ):
        raise ValueError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size != size or digest(dest) != expected:
            raise ValueError(f"Existing hash mismatch: {dest}")
        return dest
    tmp = dest.with_name(dest.name + ".part")
    prefix = None
    offset = 0
    if tmp.exists():
        if not resume or tmp.is_symlink() or tmp.stat().st_size > size:
            raise FileExistsError(tmp)
        prefix = tmp
        # A short write to ossfs2 can lose a complete block before the reported EOF.
        # Round down and refetch the last block. The prefix is never trusted without a full hash.
        length_saved = prefix.stat().st_size
        offset = max(0, (length_saved // chunk - 1) * chunk)
        tmp = dest.with_name(dest.name + ".repair")
        print("recover closed prefix", prefix, offset, flush=True)

    def read(start):
        end = min(start + chunk, size) - 1
        length = end - start + 1
        for attempt in range(6):
            p = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "300",
                    "--max-filesize",
                    str(length),
                    "-r",
                    f"{start}-{end}",
                    url,
                ],
                stdout=subprocess.PIPE,
            )
            if p.returncode == 0 and len(p.stdout) == length:
                return p.stdout
            time.sleep(2**attempt)
        raise IOError((dest, start, end, p.returncode, len(p.stdout)))

    sha = hashlib.sha256()
    with tmp.open("xb") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        # ossfs2 writes are sequential. Never append or seek in the original object.
        if prefix is not None:
            with prefix.open("rb") as saved:
                remain = offset
                while remain:
                    block = saved.read(min(remain, 8 << 20))
                    if not block:
                        raise EOFError(prefix)
                    sha.update(block)
                    stream.write(block)
                    remain -= len(block)
                if prefix.stat().st_size != length_saved:
                    raise ValueError(f"Prefix changed: {prefix}")
        pending = {}
        for start in range(offset, size, chunk):
            for pos in range(start, min(start + workers * chunk, size), chunk):
                if pos not in pending:
                    pending[pos] = pool.submit(read, pos)
            data = pending.pop(start).result()
            sha.update(data)
            for i in range(0, len(data), 8 << 20):
                stream.write(data[i : i + (8 << 20)])
            if start % (4 * chunk) == 0 or start + len(data) == size:
                print(dest.name, start + len(data), size, flush=True)
    if sha.hexdigest() != expected:
        raise ValueError(f"Upstream stream hash mismatch: {tmp} {sha.hexdigest()}")
    if tmp.stat().st_size != size or digest(tmp) != expected:
        raise ValueError(f"OSS read-back mismatch: {tmp}")
    if dest.exists():
        raise FileExistsError(dest)
    tmp.rename(dest)
    if dest.stat().st_size != size:
        raise ValueError(dest)
    print("verified", dest.name, expected, flush=True)
    return dest
