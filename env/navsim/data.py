"""NAVSIM v1.1 navtrain index and eight-camera AgentInput preprocessing."""
import argparse
import contextlib
import functools
import io
import os
import pickle
import sqlite3
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array
from nuplan.common.actor_state.state_representation import StateSE2

CAMERAS = ('cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0')
HISTORY = 4
HEIGHT, WIDTH = 256, 704
HISTORY_FIELDS = ('ego2global_translation', 'ego2global_rotation', 'ego_dynamic_state',
                  'driving_command', 'cams', 'lidar_path')


def sensor_config():
    return SensorConfig(**{name: list(range(HISTORY)) for name in CAMERAS}, lidar_pc=False)


@functools.lru_cache(maxsize=512)
def rectification(height, width, k_values, d_values):
    # Reuse maps by exact image size and camera calibration across frames/logs.
    # Cache capacity only affects eviction; train and official Agent share this function.
    original = np.asarray(k_values).reshape(3, 3)
    # Pinhole output, downsample to fit width then crop the top as in BEV-Planner.
    scale = WIDTH / width
    crop = round(height * scale) - HEIGHT
    adjusted = np.array([[scale, 0., 0.], [0., scale, -crop], [0., 0., 1.]]) @ original
    maps = cv2.initUndistortRectifyMap(original, np.asarray(d_values), None, adjusted,
                                       (WIDTH, HEIGHT), cv2.CV_16SC2)
    return adjusted.astype(np.float32), maps


def features(agent_input):
    if len(agent_input.cameras) != HISTORY or len(agent_input.ego_statuses) != HISTORY:
        raise ValueError('Expected four ordered NAVSIM history frames including the current frame')
    images = np.empty((HISTORY, len(CAMERAS), 3, HEIGHT, WIDTH), dtype=np.uint8)
    intrinsic = np.empty((HISTORY, len(CAMERAS), 3, 3), np.float32)
    extrinsic = np.tile(np.eye(4, dtype=np.float32), (HISTORY, len(CAMERAS), 1, 1))
    poses = np.tile(np.eye(4, dtype=np.float32), (HISTORY, 1, 1))
    for t, (rig, status) in enumerate(zip(agent_input.cameras, agent_input.ego_statuses)):
        x, y, yaw = status.ego_pose
        c, s = np.cos(yaw), np.sin(yaw)
        poses[t, :2, :2] = [[c, -s], [s, c]]
        poses[t, :2, 3] = [x, y]
        for n, name in enumerate(CAMERAS):
            camera = getattr(rig, name)
            rgb = camera.image
            if rgb is None or rgb.ndim != 3 or rgb.dtype != np.uint8:
                raise ValueError(f'Missing uint8 RGB image for {name}, history {t}')
            adjusted, maps = rectification(*rgb.shape[:2], tuple(np.ravel(camera.intrinsics)),
                                           tuple(np.ravel(camera.distortion)))
            intrinsic[t, n] = adjusted
            extrinsic[t, n, :3, :3] = camera.sensor2lidar_rotation
            extrinsic[t, n, :3, 3] = camera.sensor2lidar_translation
            images[t, n] = cv2.remap(rgb, *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
    current = agent_input.ego_statuses[-1]
    values = dict(images=images, intrinsics=intrinsic, camera_to_ego=extrinsic, ego_to_current=poses,
                  ego_status=np.concatenate([current.ego_velocity, current.ego_acceleration]).astype(np.float32),
                  command=np.asarray(current.driving_command, np.float32))
    return {k: torch.from_numpy(v) for k, v in values.items()}


def split_config():
    cfg = Path(os.environ['NAVSIM_DEVKIT_ROOT']) / 'navsim/planning/script/config'
    spec = yaml.safe_load((cfg / 'common/train_test_split/scene_filter/navtrain.yaml').read_text())
    groups = yaml.safe_load((cfg / 'training/default_train_val_test_log_split.yaml').read_text())
    del spec['_target_'], spec['_convert_']
    names = set(spec['log_names'])
    train, val = (names.intersection(groups[k]) for k in ('train_logs', 'val_logs'))
    if train & val or train | val != names or spec['num_history_frames'] != HISTORY:
        raise ValueError('Invalid official navtrain log partition or history length')
    return spec, {name: 'train' if name in train else 'val' for name in sorted(names)}


def build_index(path, data_root):
    """Filter one log at a time. Materialize only labels and four frames of sensor metadata."""
    if path.exists():
        raise FileExistsError(path)
    spec, logs = split_config()
    expected = set(spec['tokens'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.sqlite', delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with contextlib.closing(sqlite3.connect(stage)) as db:
            # Keep secondary-index pages local while inserting random token keys on PolarFS.
            db.execute('PRAGMA cache_size=-65536')
            db.execute('CREATE TABLE scenes(token TEXT PRIMARY KEY, split TEXT, data BLOB)')
            actual = set()
            for i, (name, split) in enumerate(logs.items()):
                scene_filter = SceneFilter(**dict(spec, log_names=[name]))
                loader = SceneLoader(data_root / 'navsim_logs/trainval', data_root / 'sensor_blobs/trainval',
                                     scene_filter, SensorConfig.build_no_sensors())
                pose_cache = {}
                for token, frames in loader.scene_frames_dicts.items():
                    for frame in frames[:HISTORY+8]:
                        key = frame['token']
                        if key not in pose_cache:
                            if not np.array_equal(frame['lidar2ego'], np.eye(4)):
                                raise ValueError(f'Non-identity lidar-to-rear-axle at {key}')
                            pose_cache[key] = Scene._build_ego_status(frame).ego_pose
                    poses = [pose_cache[f['token']] for f in frames[HISTORY-1:HISTORY+8]]
                    target = convert_absolute_to_relative_se2_array(StateSE2(*poses[0]), np.asarray(poses[1:]))
                    history = [{k: f[k] for k in HISTORY_FIELDS} for f in frames[:HISTORY]]
                    data = zlib.compress(pickle.dumps((history, target.astype(np.float32)), protocol=5), 1)
                    db.execute('INSERT INTO scenes VALUES(?,?,?)', (token, split, data))
                    actual.add(token)
                if (i + 1) % 50 == 0:
                    db.commit()
                    print(f'{i + 1}/{len(logs)} logs, {len(actual)} samples', flush=True)
            if actual != expected:
                raise ValueError(f'Official split mismatch: missing {len(expected-actual)}, extra {len(actual-expected)}')
            db.execute('CREATE INDEX by_split ON scenes(split)')
            db.commit()
            print(db.execute('SELECT split, count(*) FROM scenes GROUP BY split').fetchall(), flush=True)
        os.link(stage, path)
    finally:
        stage.unlink(missing_ok=True)


class NavtrainDataset(torch.utils.data.Dataset):
    def __init__(self, index, data_root, split):
        self.uri = Path(index).resolve().as_uri() + '?mode=ro&immutable=1'
        self.blobs = Path(data_root) / 'sensor_blobs/trainval'
        self.db = None
        with contextlib.closing(sqlite3.connect(self.uri, uri=True)) as db:
            self.ids = [row[0] for row in db.execute('SELECT rowid FROM scenes WHERE split=? ORDER BY rowid', (split,))]
        if not self.ids:
            raise ValueError(f'Empty {split} split')

    def __len__(self):
        return len(self.ids)

    def record(self, idx):
        if self.db is None:
            cv2.setNumThreads(1)
            self.db = sqlite3.connect(self.uri, uri=True)
        token, data = self.db.execute('SELECT token,data FROM scenes WHERE rowid=?', (self.ids[idx],)).fetchone()
        history, target = pickle.loads(zlib.decompress(data))
        return token, history, target

    def sample(self, token, history, target):
        try:
            agent_input = AgentInput.from_scene_dict_list(history, self.blobs, HISTORY, sensor_config())
            return features(agent_input), torch.from_numpy(target)
        except Exception as exc:
            raise RuntimeError(f'NAVSIM sample {token} failed') from exc

    def __getitem__(self, idx):
        return self.sample(*self.record(idx))


def lidar_depth_blocks(lidar_file, intrinsics, camera_to_ego, downsample=16, depth_range=(1.0, 60.0)):
    """Project the current merged LiDAR sweep into the rectified cameras and min-pool per 16x16 block.

    NAVSIM lidar-to-rear-axle is identity (checked when indexing), so camera_to_ego = sensor2lidar.
    Returns float32 (cameras, H/16, W/16) metric depth; 0 means no LiDAR return in the block.
    """
    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud
    with open(lidar_file, 'rb') as stream:
        pts = LidarPointCloud.from_buffer(io.BytesIO(stream.read()), 'pcd').points[:3].T.astype(np.float64)
    h_blk, w_blk = HEIGHT // downsample, WIDTH // downsample
    gt_depth = np.zeros((len(intrinsics), h_blk, w_blk), dtype=np.float32)
    for c in range(len(intrinsics)):
        e2c = np.linalg.inv(camera_to_ego[c].astype(np.float64))
        pts_cam = pts @ e2c[:3, :3].T + e2c[:3, 3]
        z = pts_cam[:, 2]
        m = (z >= depth_range[0]) & (z < depth_range[1])
        if not m.any():
            continue
        uv = pts_cam[m] @ intrinsics[c].astype(np.float64).T
        u, v, zc = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2], z[m]
        inside = (u >= 0.0) & (u < float(WIDTH)) & (v >= 0.0) & (v < float(HEIGHT))
        if not inside.any():
            continue
        grid = np.full((h_blk, w_blk), np.inf, dtype=np.float64)
        np.minimum.at(grid, ((v[inside] // downsample).astype(np.int32), (u[inside] // downsample).astype(np.int32)), zc[inside])
        valid = np.isfinite(grid)
        gt_depth[c, valid] = grid[valid].astype(np.float32)
    return gt_depth


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Index the complete official navtrain split')
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=os.getenv('OPENSCENE_DATA_ROOT'))
    args = parser.parse_args()
    build_index(args.index, args.data_root)
