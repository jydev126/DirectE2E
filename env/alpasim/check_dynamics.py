"""Compare the stored NuPlan vectors with independent 10 Hz pose differences."""

import json
import os
from pathlib import Path

import numpy as np

from .scene import PILOT, body_to_local, load


def project(yaw, local):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([local[:, 0] * c + local[:, 1] * s, -local[:, 0] * s + local[:, 1] * c])


def check(scene):
    rig = load(scene, raw_dynamics=True).rig
    tr = rig.trajectory
    t = tr.timestamps_us.astype(np.float64) / 1e6
    v = np.gradient(tr.positions[:, :2].astype(np.float64), t, axis=0)
    a = np.gradient(v, t, axis=0)
    result = dict(scene=scene, first_yaw_deg=np.rad2deg(float(tr.yaws[0])))
    for key, vec, raw in [
        ("v", v, rig.recorded_rig_linear_velocities_in_local),
        ("a", a, rig.recorded_rig_linear_accelerations_in_local),
    ]:
        stored = raw[:, :2]
        body = project(tr.yaws, vec)
        corrected = body_to_local(raw, tr.yaws)
        np.testing.assert_allclose(project(tr.yaws, corrected), stored, atol=1e-5)
        assert np.median(np.linalg.norm(stored - body, axis=1)) < np.median(
            np.linalg.norm(stored - vec, axis=1)
        )

        def diff(est):
            return np.linalg.norm(stored[1:-1] - est[1:-1], axis=1)

        result[key] = dict(
            stored=stored[0].tolist(),
            corrected_map=corrected[0].tolist(),
            pose_diff_world=vec[0].tolist(),
            pose_diff_body=body[0].tolist(),
            world_error=np.median(diff(vec)),
            body_error=np.median(diff(body)),
        )
    return result


if __name__ == "__main__":
    out = []
    for scene in json.loads(PILOT.read_text())["scenes"]:
        row = check(scene)
        print(json.dumps(row, allow_nan=False), flush=True)
        out.append(row)
    (Path(os.environ["ALPASIM_RUNTIME"]) / "dynamics.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
