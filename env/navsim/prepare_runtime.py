"""Prepare writable map-lock/cache directories alongside read-only source maps."""
import os
from pathlib import Path


def main():
    src = Path(os.environ['OPENSCENE_DATA_ROOT']) / 'maps'
    dst = Path(os.environ['NUPLAN_MAPS_ROOT'])
    if not (src / 'nuplan-maps-v1.0.json').is_file():
        raise FileNotFoundError(src / 'nuplan-maps-v1.0.json')
    for item in src.rglob('*'):
        if item.is_file():
            target = dst / item.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(item.resolve())
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.script import run_metric_caching, run_pdm_score
    print('NAVSIM SceneLoader, official cache and PDMS entry points imported')


if __name__ == '__main__':
    main()
