"""Copy selected already-prepared Python 3.12 packages into this project's venv.

No package resolver, system mutation, or Torch installation is performed.
"""
from importlib import metadata
from pathlib import Path
import shutil
import sys

source = Path("/ada/yjy/venvs/uniad-ppu/lib/python3.12/site-packages")
target = Path(sys.prefix) / "lib/python3.12/site-packages"
assert sys.prefix.startswith("/ada/yjy/DirectE2E/.venv"), sys.prefix
assert target.is_dir()
wanted = {
    "addict", "descartes", "imageio", "lazy-loader", "lyft-dataset-sdk",
    "motmetrics", "numpy", "nuscenes-devkit", "pyquaternion", "scikit-image",
    "terminaltables", "tifffile", "trimesh", "yapf",
}
found = set()
for dist in metadata.distributions(path=[str(source)]):
    name = dist.metadata["Name"].lower().replace("_", "-")
    if name not in wanted:
        continue
    found.add(name)
    for rel in dist.files or []:
        src = source / rel
        dst = target / rel
        # Skip entry points outside site-packages and generated caches.
        if ".." in rel.parts or "__pycache__" in rel.parts or not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print("Copied", name, dist.version, flush=True)
assert found == wanted, sorted(wanted - found)
