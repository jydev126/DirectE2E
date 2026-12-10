"""Standalone nuScenes Dataset using zero-copy IndexedSerializedInfos (mmap, no host OOM)."""
import json
from pathlib import Path

import cv2
import numpy as np
from pyquaternion import Quaternion
import torch
from torch.utils.data import Dataset

from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos

CAMERAS = (
    'CAM_FRONT_LEFT',
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT',
    'CAM_BACK',
    'CAM_BACK_RIGHT',
)
HEIGHT, WIDTH = 256, 704


def _pose_matrix(translation, rotation):
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Quaternion(rotation).rotation_matrix
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _resize_crop_image(bgr_img, intrinsic):
    h, w = bgr_img.shape[:2]
    scale = WIDTH / float(w)
    new_h = round(h * scale)
    crop_top = new_h - HEIGHT
    resized = cv2.resize(bgr_img, (WIDTH, new_h), interpolation=cv2.INTER_LINEAR)
    cropped = resized[crop_top : crop_top + HEIGHT, :WIDTH]
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)

    sx = WIDTH / float(w)
    sy = new_h / float(h)
    post = np.array(
        [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5 - crop_top], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    adj_k = (post @ np.asarray(intrinsic, dtype=np.float64)).astype(np.float32)
    return rgb, adj_k


class NuScenesE2EDataset(Dataset):
    """Memory-safe nuScenes dataset (mmap records + mmap offline supervision cache)."""

    def __init__(
        self,
        data_root,
        cache_dir,
        split='train',
        history_frames=4,
        cameras=CAMERAS,
        filter_incomplete_future=False,
        load_depth=False,
    ):
        self.data_root = Path(data_root)
        self.cache_dir = Path(cache_dir) / split
        self.split = split
        self.history_frames = int(history_frames)
        self.cameras = tuple(cameras)
        self.filter_incomplete_future = bool(filter_incomplete_future)
        self.load_depth = bool(load_depth)

        self.infos = IndexedSerializedInfos(str(self.data_root / f'bev-next-nuscenes_infos_{split}.pkl'))
        self.tokens = json.loads((self.cache_dir / 'tokens.json').read_text())
        self.length = len(self.tokens)
        expected = [str(self.infos.tokens[i]) for i in range(self.length)]
        if expected != self.tokens:
            raise ValueError(f'Cache tokens do not match prefix of indexed nuScenes {split} infos')

        starts = np.asarray(self.infos.starts, dtype=bool)
        total = len(self.infos)
        self.history_indices = []
        self.future_indices = []
        scene_start = 0
        for idx in range(self.length):
            if starts[idx]:
                scene_start = idx
            hist = [max(scene_start, idx - (self.history_frames - 1 - k)) for k in range(self.history_frames)]
            fut = []
            stopped = False
            for t in range(1, 7):
                j = idx + t
                if stopped or j >= total or starts[j]:
                    stopped = True
                    fut.append(-1)
                else:
                    fut.append(j)
            self.history_indices.append(hist)
            self.future_indices.append(fut)

        if self.filter_incomplete_future:
            self.active_indices = [
                idx for idx in range(self.length) if self.future_indices[idx][-1] >= 0
            ]
        else:
            self.active_indices = list(range(self.length))

        self.arrays = {
            name: np.load(self.cache_dir / f'{name}.npy', mmap_mode='r')
            for name in (
                'future_boxes',
                'future_valid',
                'sdf',
                'lane_dir',
                'pseudo',
                'pseudo_valid',
                'has_valid_map',
                'sample_weight',
                'e_kin',
            )
        }

    def __len__(self):
        return len(self.active_indices)

    def _resolve_sensor_path(self, raw_path, kind='Camera image'):
        p = Path(raw_path)
        if p.is_file():
            return p
        marker = 'samples/'
        s = str(raw_path)
        if marker in s:
            cand = self.data_root / s[s.index(marker) :]
            if cand.is_file():
                return cand
        raise FileNotFoundError(f'{kind} not found: {raw_path}')

    def _resolve_cam_path(self, raw_path):
        return self._resolve_sensor_path(raw_path, kind='Camera image')

    def _project_lidar_depth_blocks(self, curr, intrinsics_curr, cam2ego_curr):
        """Project current-frame LiDAR to 6 cameras and min-pool to (6, 16, 44) blocks (16x downsample)."""
        lidar_path = self._resolve_sensor_path(curr['lidar_path'], kind='LiDAR file')
        pts = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 5)[:, :3]
        l2e_r = Quaternion(curr['lidar2ego_rotation']).rotation_matrix
        l2e_t = np.asarray(curr['lidar2ego_translation'], dtype=np.float64)
        pts_ego = pts.astype(np.float64) @ l2e_r.T + l2e_t

        h_blk, w_blk = HEIGHT // 16, WIDTH // 16
        gt_depth = np.zeros((len(self.cameras), h_blk, w_blk), dtype=np.float32)
        intr = intrinsics_curr.astype(np.float64)
        c2e = cam2ego_curr.astype(np.float64)
        for c in range(len(self.cameras)):
            e2c = np.linalg.inv(c2e[c])
            pts_cam = pts_ego @ e2c[:3, :3].T + e2c[:3, 3]
            z = pts_cam[:, 2]
            m = (z >= 1.0) & (z < 60.0)
            if not m.any():
                continue
            uv = pts_cam[m] @ intr[c].T
            u = uv[:, 0] / uv[:, 2]
            v = uv[:, 1] / uv[:, 2]
            zc = z[m]
            in_img = (u >= 0.0) & (u < float(WIDTH)) & (v >= 0.0) & (v < float(HEIGHT))
            if not in_img.any():
                continue
            bx = (u[in_img] // 16.0).astype(np.int32)
            by = (v[in_img] // 16.0).astype(np.int32)
            zb = zc[in_img]
            grid = np.full((h_blk, w_blk), np.inf, dtype=np.float64)
            np.minimum.at(grid, (by, bx), zb)
            valid = np.isfinite(grid)
            if valid.any():
                gt_depth[c, valid] = grid[valid].astype(np.float32)
        return gt_depth

    def __getitem__(self, item_idx):
        cv2.setNumThreads(1)
        idx = self.active_indices[item_idx]
        hist_ids = self.history_indices[idx]
        curr = self.infos[idx]
        curr_e2g = _pose_matrix(curr['ego2global_translation'], curr['ego2global_rotation'])
        curr_g2e = np.linalg.inv(curr_e2g)

        images = np.empty((self.history_frames, len(self.cameras), 3, HEIGHT, WIDTH), dtype=np.uint8)
        intrinsics = np.empty((self.history_frames, len(self.cameras), 3, 3), dtype=np.float32)
        cam2ego = np.tile(np.eye(4, dtype=np.float32), (self.history_frames, len(self.cameras), 1, 1))
        ego2curr = np.tile(np.eye(4, dtype=np.float32), (self.history_frames, 1, 1))

        decoded_cache = {}
        for t, hidx in enumerate(hist_ids):
            frame = curr if hidx == idx else self.infos[hidx]
            prev_e2g = _pose_matrix(frame['ego2global_translation'], frame['ego2global_rotation'])
            ego2curr[t] = (curr_g2e @ prev_e2g).astype(np.float32)
            if hidx in decoded_cache:
                images[t], intrinsics[t], cam2ego[t] = decoded_cache[hidx]
                continue
            for c, cname in enumerate(self.cameras):
                cam = frame['cams'][cname]
                bgr = cv2.imread(str(self._resolve_cam_path(cam['data_path'])), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f'Failed reading {cam["data_path"]}')
                rgb, adj_k = _resize_crop_image(bgr, cam['cam_intrinsic'])
                images[t, c] = rgb
                intrinsics[t, c] = adj_k
                cam2ego[t, c, :3, :3] = Quaternion(cam['sensor2ego_rotation']).rotation_matrix.astype(np.float32)
                cam2ego[t, c, :3, 3] = np.asarray(cam['sensor2ego_translation'], dtype=np.float32)
            decoded_cache[hidx] = (images[t], intrinsics[t], cam2ego[t])

        lcf = np.asarray(curr['gt_ego_lcf_feat'], dtype=np.float32)
        ego_status = np.nan_to_num(lcf[:4], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        command = np.asarray(curr['gt_ego_fut_cmd'], dtype=np.float32).reshape(3)

        gt_xy = np.cumsum(np.asarray(curr['gt_ego_fut_trajs'], dtype=np.float32), axis=0)[:6]
        fut_valid = np.asarray(curr['gt_ego_fut_masks'])[:6].astype(bool)
        gt_yaw = np.zeros(6, dtype=np.float32)
        for t, fidx in enumerate(self.future_indices[idx]):
            if fidx >= 0 and fut_valid[t]:
                f_info = self.infos[fidx]
                f_e2g = _pose_matrix(f_info['ego2global_translation'], f_info['ego2global_rotation'])
                rel = curr_g2e @ f_e2g
                gt_yaw[t] = float(np.arctan2(rel[1, 0], rel[0, 0]))
            elif t > 0:
                gt_yaw[t] = gt_yaw[t - 1]
        target = np.concatenate((gt_xy, gt_yaw[:, None]), axis=-1).astype(np.float32)

        features = dict(
            images=torch.from_numpy(images),
            intrinsics=torch.from_numpy(intrinsics),
            camera_to_ego=torch.from_numpy(cam2ego),
            ego_to_current=torch.from_numpy(ego2curr),
            ego_status=torch.from_numpy(ego_status),
            command=torch.from_numpy(command),
        )
        labels = dict(
            target=torch.from_numpy(target),
            fut_valid=torch.from_numpy(fut_valid),
            **{k: torch.from_numpy(np.array(v[idx])) for k, v in self.arrays.items()},
        )
        if self.load_depth:
            labels['gt_depth'] = torch.from_numpy(
                self._project_lidar_depth_blocks(curr, intrinsics[-1], cam2ego[-1])
            )
        return features, labels
