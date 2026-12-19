"""Pass an asymmetric RGB fixture over the actual EMA socket, and verify the backbone input."""

from types import SimpleNamespace

import numpy as np


def sample():
    k = np.array([[440.0, 0, 352.0], [0, 445.0, 198.0], [0, 0, 1.0]])
    d = np.array([0.01, -0.005, 0.001, 0.002] + [0.0] * 8)
    cameras = []
    for i in range(8):
        ext = np.eye(4)
        ext[0, 3] = i * 0.2
        cameras.append(((396, 704), k, d, ext))
    rgb = [
        [np.full((396, 704, 3), [201 - t, 100 + i, 23 + t + i], np.uint8) for i in range(8)]
        for t in range(4)
    ]
    for t, sweep in enumerate(rgb):
        for i, image in enumerate(sweep):
            image[200:290, 200:350] = [12 + i, 13 + t, 42]
    return (
        rgb,
        cameras,
        np.tile(np.eye(4), (4, 1, 1)),
        [5.0, 0.0, 0.0, 0.0],
        np.eye(4, dtype=np.float32)[1],
    )


def verify(net, cfg, x):
    import torch
    from env.navsim import data

    rgb, cameras, _, status, command = sample()
    rigs = []
    for sweep in rgb:
        rig = {}
        for name, image, (_, k, d, c) in zip(data.CAMERAS, sweep, cameras, strict=True):
            rig[name] = SimpleNamespace(
                image=image,
                intrinsics=k,
                distortion=d,
                sensor2lidar_rotation=c[:3, :3],
                sensor2lidar_translation=c[:3, 3],
            )
        rigs.append(SimpleNamespace(**rig))
    s = SimpleNamespace(
        ego_pose=np.zeros(3),
        ego_velocity=status[:2],
        ego_acceleration=status[2:],
        driving_command=command,
    )
    expected = data.features(SimpleNamespace(cameras=rigs, ego_statuses=[s] * 4))
    for k, val in expected.items():
        torch.testing.assert_close(x[k][0], val, rtol=0, atol=0)
    spec = cfg["normalize_cfg"]
    mean, std = [torch.tensor(spec[key]).reshape(1, 3, 1, 1) for key in ("mean", "std")]
    torch.testing.assert_close(net.image_mean, mean)
    torch.testing.assert_close(net.image_std, std)
    print(
        "feature exact",
        list(expected),
        "shape",
        tuple(expected["images"].shape),
        "mean",
        spec["mean"],
        "std",
        spec["std"],
    )

    def check(mod, args):
        raw = expected["images"][3]
        norm = (raw.flip(1).float() - mean) / std
        torch.testing.assert_close(args[0], norm, rtol=0, atol=0)
        print(
            "RGB",
            raw[0, :, 100, 100].tolist(),
            "BGR",
            raw[0, :, 100, 100].flip(0).tolist(),
            "backbone",
            args[0][0, :, 100, 100].tolist(),
            "max_abs_diff",
            float((args[0] - norm).abs().max()),
        )
        handle.remove()

    handle = net.img_backbone.register_forward_pre_hook(check)


def command_signs():
    import os
    import pickle
    import sqlite3
    import zlib
    from contextlib import closing
    from pathlib import Path

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    index = Path("work_dirs/cuda5090/v4/navtrain.sqlite").resolve()
    by_command = [[] for _ in range(4)]
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for (blob,) in db.execute(
            "SELECT data FROM scenes NOT INDEXED WHERE split='train' ORDER BY rowid"
        ):
            hist, target = pickle.loads(zlib.decompress(blob))
            cmd = hist[-1]["driving_command"]
            assert np.shape(cmd) == (4,) and np.sum(cmd) == 1
            by_command[int(np.argmax(cmd))].append(target[-1, :])
    for i, group in enumerate(by_command):
        if group:
            print("command", i, "n", len(group), "median_4s_x_y_yaw", np.median(group, axis=0).tolist())
    assert sum(map(len, by_command)) == 85109
    assert np.median(by_command[0], axis=0)[1] > 0 > np.median(by_command[2], axis=0)[1]


if __name__ == "__main__":
    command_signs()
