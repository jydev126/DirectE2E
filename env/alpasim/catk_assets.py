"""Stage official CAT-K assets using the pinned Git LFS objects."""

import os
import re
import shutil
from pathlib import Path

from env.alpasim.assets import HOT, OSS, download, sha

REV = "8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d"


def main():
    repo = Path(os.environ["ALPASIM_RUNTIME"]) / "services"
    assert (repo / "COMMIT").read_text().strip() == REV
    entries = sorted((repo / "data/trafficsim-models").glob("*/*"))
    assert len(entries) == 4
    for path in entries:
        name = path.relative_to(repo)
        digest, size = re.search(r"oid sha256:([a-f0-9]{64})\nsize (\d+)", path.read_text()).groups()
        url = f"https://media.githubusercontent.com/media/NVlabs/alpasim/{REV}/{name}"
        src = download(url, OSS / name, int(size), digest, chunk=16 << 20)
        dest = HOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(src, dest)
        if sha(dest) != digest:
            raise ValueError(dest)
        print(name, size, digest)


if __name__ == "__main__":
    main()
