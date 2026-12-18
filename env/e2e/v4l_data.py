"""V4-L dataset: isotropic resize + minimal crop for 1280x736 front and 640x368 surround."""
from functools import lru_cache

import cv2
import numpy as np
import torch

from env.e2e.v4_data import V4Dataset
from env.navsim import data


@lru_cache(maxsize=256)
def rectify_map_isotropic(k_values, distortion, src_hw, dst_hw):
    """Build pixel-center-aligned isotropic scale + minimal crop rectification map."""
    h_in, w_in = src_hw
    h_out, w_out = dst_hw
    # Isotropic scale so scaled image covers dst_hw without black borders
    scale = max(w_out / float(w_in), h_out / float(h_in))
    scaled_w = w_in * scale
    scaled_h = h_in * scale
    # Center-crop horizontally; if vertical excess exists, crop 75% top / 25% bottom
    crop_x = 0.5 * (scaled_w - w_out)
    crop_y = 0.75 * (scaled_h - h_out)

    # Pixel-center convention: u' = scale*(u + 0.5) - crop_x - 0.5
    affine = np.array([
        [scale, 0.0, 0.5 * scale - crop_x - 0.5],
        [0.0, scale, 0.5 * scale - crop_y - 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    k_src = np.asarray(k_values, dtype=np.float64).reshape(3, 3)
    k_dst = affine @ k_src
    maps = cv2.initUndistortRectifyMap(
        k_src, np.asarray(distortion, dtype=np.float64),
        None, k_dst, (w_out, h_out), cv2.CV_16SC2,
    )
    return k_dst.astype(np.float32), maps


def lidar_depth_blocks_hw(points, intrinsics, camera_to_ego, dst_hw, downsample=16, max_depth=108.0):
    """Project LiDAR points into per-camera stride-16 minimum depth blocks."""
    n_cams = len(intrinsics)
    h_out, w_out = dst_hw
    fh, fw = h_out // downsample, w_out // downsample
    out = np.zeros((n_cams, fh, fw), dtype=np.float32)
    if len(points) == 0:
        return out
    xyz = points[:, :3].astype(np.float64)
    for c in range(n_cams):
        c2e = camera_to_ego[c].astype(np.float64)
        e2c_r = c2e[:3, :3].T
        e2c_t = -e2c_r @ c2e[:3, 3]
        cam_pts = xyz @ e2c_r.T + e2c_t
        z = cam_pts[:, 2]
        valid = (z >= 1.0) & (z < max_depth)
        if not np.any(valid):
            continue
        cam_pts = cam_pts[valid]
        z = z[valid]
        uv = (cam_pts @ intrinsics[c].astype(np.float64).T)
        u = uv[:, 0] / z
        v = uv[:, 1] / z
        in_img = (u >= 0.0) & (u < w_out) & (v >= 0.0) & (v < h_out)
        if not np.any(in_img):
            continue
        bu = np.floor(u[in_img] / downsample).astype(np.int64)
        bv = np.floor(v[in_img] / downsample).astype(np.int64)
        dz = z[in_img].astype(np.float32)
        grid = np.full((fh, fw), np.inf, dtype=np.float32)
        np.minimum.at(grid, (bv, bu), dz)
        grid[~np.isfinite(grid)] = 0.0
        out[c] = grid
    return out


def v4l_features(agent, front_hw=(736, 1280), other_hw=(368, 640)):
    """Extract 4-frame mixed-resolution features with isotropic rectification."""
    x = data.features(agent)
    front = np.empty((data.HISTORY, 1, 3, *front_hw), dtype=np.uint8)
    other = np.empty((data.HISTORY, 7, 3, *other_hw), dtype=np.uint8)
    intrinsics = np.empty((data.HISTORY, 8, 3, 3), dtype=np.float32)

    for t, rig in enumerate(agent.cameras):
        cams = [getattr(rig, name) for name in data.CAMERAS]
        for idx, cam in enumerate(cams):
            hw = front_hw if idx == 0 else other_hw
            src_hw = cam.image.shape[:2]
            k_dst, maps = rectify_map_isotropic(
                tuple(np.ravel(cam.intrinsics)),
                tuple(np.ravel(cam.distortion)),
                src_hw,
                hw,
            )
            intrinsics[t, idx] = k_dst
            rect = cv2.remap(cam.image, *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
            if idx == 0:
                front[t, 0] = rect
            else:
                other[t, idx - 1] = rect

    x['front'] = torch.from_numpy(front)
    x['images'] = torch.from_numpy(other)
    x['intrinsics'] = torch.from_numpy(intrinsics)
    return x


class V4LDataset(V4Dataset):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)
        spec = cfg['v4l']
        self.front_hw = tuple(spec['front_hw'])
        self.other_hw = tuple(spec['other_hw'])
        if any(s % 16 for s in self.front_hw + self.other_hw):
            raise ValueError('V4-L resolutions must be divisible by 16')

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        token, history, target = self.record(index)
        if token != self.tokens[index]:
            raise ValueError('V4-L image/label mismatch')
        agent = data.AgentInput.from_scene_dict_list(
            history, self.blobs, data.HISTORY, data.sensor_config(),
        )
        x = v4l_features(agent, self.front_hw, self.other_hw)
        y = self.labels(index, torch.from_numpy(target))

        fh_f, fw_f = self.front_hw[0] // 16, self.front_hw[1] // 16
        fh_o, fw_o = self.other_hw[0] // 16, self.other_hw[1] // 16
        y['gt_depth_front'] = torch.zeros(1, fh_f, fw_f, dtype=torch.float32)
        y['gt_depth_other'] = torch.zeros(7, fh_o, fw_o, dtype=torch.float32)
        if self.load_depth or index in self.depth_subset:
            lidar_path = self.blobs / history[-1]['lidar_path']
            import io
            from nuplan.database.utils.pointclouds.lidar import LidarPointCloud
            points = LidarPointCloud.from_buffer(io.BytesIO(lidar_path.read_bytes()), 'pcd').points[:3].T
            k_cur = x['intrinsics'][-1].numpy()
            c2e_cur = x['camera_to_ego'][-1].numpy()
            y['gt_depth_front'] = torch.from_numpy(
                lidar_depth_blocks_hw(points, k_cur[:1], c2e_cur[:1], self.front_hw, 16, 108.0),
            )
            y['gt_depth_other'] = torch.from_numpy(
                lidar_depth_blocks_hw(points, k_cur[1:], c2e_cur[1:], self.other_hw, 16, 60.0),
            )
        return x, y
