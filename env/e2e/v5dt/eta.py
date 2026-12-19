"""Read exactly updates 1–100. Do not monitor subsequent steps or control the process."""
from pathlib import Path
import json

from env.e2e.v5d.eta import estimate

root = Path('work_dirs/e2e')
work = root/'navsim_v5d_temporal'


def write_estimate():
    timing = estimate(work, root/'navsim_v5d_surf_field/train/val')
    (work/'eta100.json').write_text(json.dumps(timing, indent=2, allow_nan=False)+'\n')
    return timing


if __name__ == '__main__':
    print(json.dumps(write_estimate(), indent=2))
