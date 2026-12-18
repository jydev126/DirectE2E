"""Read-only audit of all gate samples with exactly the production geometry and masks."""
from concurrent.futures import ProcessPoolExecutor
import math
import os
import time

import numpy as np
import torch

from env.e2e.build_v5d_cache import load_frame
from env.e2e.v3_data import manifest
from env.e2e.v5d_common import (CACHE, WORK, config, gate_indices, planner_type, precision,
                                read, save, sha)


def one(row):
    from directe2e_heads.surface_field_v5d import surface_geometry
    x = load_frame('train', row)
    geo = surface_geometry(*(torch.from_numpy(x[k]).float()[None] for k in ('depth_shell', 'ego2cam', 'K')))
    index = geo['index'][geo['air']]
    count = torch.bincount(index, minlength=1280).view(2, 20, 32)
    occupied = count > 0
    xyz = geo['p'][geo['air']]
    radius = xyz[:, :2].norm(dim=-1)
    ground = xyz[:, 2] <= .45
    far = (radius >= 50.) & (radius <= 150.)
    # Front optical axis in ego coordinates. Positive values indicate an upward pitch.
    pitch = math.degrees(math.asin(float(x['ego2cam'][0, 2, 2])))
    if not occupied.any() or not torch.isfinite(xyz).all():
        raise ValueError(f'Empty or invalid driving volume: {row["token"]}')
    far_counts = [int(index[far & layer].unique().numel()) for layer in (ground, ~ground)]
    return occupied.numpy(), pitch, far_counts, float(radius[ground].max()) if ground.any() else 0.


def summarize(occ, far, distance, pitch):
    return dict(n=len(occ), occupied=float(occ.mean()), pitch_deg=[float(pitch.min()), float(pitch.max())],
                far_ground_frames=float((far[:, 0] > 0).mean()), far_high_frames=float((far[:, 1] > 0).mean()),
                far_slots_mean=far.mean(0).tolist(), max_ground_m_p10_50_90=np.percentile(distance, [10, 50, 90]).tolist(),
                ring_ground=occ[:, 0].mean((0, 2)).tolist(), ring_high=occ[:, 1].mean((0, 2)).tolist())


def main():
    if os.environ['CUDA_VISIBLE_DEVICES'] != '':
        raise RuntimeError('Coverage audit is CPU-only')
    precision()
    torch.set_num_threads(1)
    planner_type()
    cfg = config()
    source = CACHE/'gate_train.json'
    rows = read(source)['records']
    train = manifest(cfg['manifests'], 'train')
    if [r['index'] for r in rows] != gate_indices() or any(
            r['token'] != train[r['index']]['token'] for r in rows):
        raise ValueError('Gate frame mismatch')
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=16) as pool:
        occ, pitch, far, distance = map(np.asarray, zip(*pool.map(one, rows, chunksize=4)))
    logs = np.array([train[r['index']]['log'] for r in rows])
    groups = {}
    for key in np.unique(logs):
        mask = logs == key
        groups[key] = summarize(occ[mask], far[mask], distance[mask], pitch[mask])
    cuts = np.unique(np.percentile(pitch, [25, 50, 75]))
    bins = []
    for i in np.unique(np.digitize(pitch, cuts)):
        mask = np.digitize(pitch, cuts) == i
        bins.append(summarize(occ[mask], far[mask], distance[mask], pitch[mask]))
    np.savez_compressed(WORK/'coverage.npz', occupied=occ, pitch=pitch, logs=logs, far=far,
                        distance=distance, indices=gate_indices())
    save(WORK/'coverage_logs.json', groups)
    # Empty rings next to the sensor are expected. A missing height layer, missing sector
    # or complete loss of distant returns in a pitch group must block automatic progression.
    checks = dict(both_heights_per_pitch=all(min(r['far_slots_mean']) > 0 for r in bins),
                  all_azimuths=bool(occ.any((0, 1, 2)).all()), all_frames=bool(occ.any((1, 2, 3)).all()))
    result = dict(summary=summarize(occ, far, distance, pitch), pitch_groups=bins, logs=len(groups),
                  seconds=time.monotonic()-start, source=sha(source), checks=checks, passed=all(checks.values()),
                  ring_edges_m=np.geomspace(.5, 150., 21).tolist())
    save(WORK/'coverage.json', result)
    print(result, flush=True)
    if not result['passed']:
        raise RuntimeError('Surface coverage failed')


if __name__ == '__main__':
    main()
