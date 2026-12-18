"""Camera geometry shared by training, validation, official exports and deployment."""
from env.e2e.v4l_runtime import load_config
import io
import cv2
import numpy as np
import torch
from env.e2e.v4l_data import rectify_map_isotropic
from env.e2e.v4_data import V4Dataset
from env.navsim import data
from mmdet3d.models.navsim_planner_navcart import Navcart

CONFIG = 'configs/e2e/navsim_v4l_navcart.json'


def build_model(cfg, load_pretrained=True):
    with np.load(cfg['control_anchors']) as archive:
        m = Navcart(cfg, torch.from_numpy(archive['anchors']).float())
    if load_pretrained:
        m.load_nuimages(cfg['v4l']['nuimages_ckpt'])
    return m


def features(agent):
    assert len(agent.cameras) == len(agent.ego_statuses) == 4
    images = np.zeros((4, 8, 3, 560, 960), np.uint8)
    k = np.empty((4, 8, 3, 3), np.float32)
    ext = np.tile(np.eye(4, dtype=np.float32), (4, 8, 1, 1))
    poses = np.tile(np.eye(4, dtype=np.float32), (4, 1, 1))
    for t, (rig, status) in enumerate(zip(agent.cameras, agent.ego_statuses)):
        x, y, yaw = status.ego_pose
        c, s = np.cos(yaw), np.sin(yaw)
        poses[t, :2, :2] = [[c, -s], [s, c]]
        poses[t, :2, 3] = [x, y]
        for i, name in enumerate(data.CAMERAS):
            cam = getattr(rig, name)
            rgb = cam.image
            assert rgb.dtype == np.uint8 and rgb.shape[2] == 3
            adj, maps = rectify_map_isotropic(tuple(np.ravel(cam.intrinsics)), tuple(np.ravel(cam.distortion)),
                                              rgb.shape[:2], (552, 960))
            k[t, i] = adj
            k[t, i, 1, 2] += 4
            ext[t, i, :3, :3] = cam.sensor2lidar_rotation
            ext[t, i, :3, 3] = cam.sensor2lidar_translation
            images[t, i, :, 4:-4] = cv2.remap(rgb, *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
    cur = agent.ego_statuses[-1]
    out = dict(images=images, intrinsics=k, camera_to_ego=ext, ego_to_current=poses,
               ego_status=np.concatenate([cur.ego_velocity, cur.ego_acceleration]).astype(np.float32),
               command=np.asarray(cur.driving_command, np.float32))
    return {key: torch.from_numpy(v) for key, v in out.items()}


class Dataset(V4Dataset):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)
        self.train = split == 'train'
        assert cfg['v4l']['input_hw'] == [560,960] and cfg['v4l']['active_hw'] == [552,960]
        assert cfg['v4l']['pad_y'] == 4

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        tok, history, target = self.record(index)
        assert tok == self.tokens[index]
        x = features(data.AgentInput.from_scene_dict_list(history, self.blobs, 4, data.sensor_config()))
        if not self.train:
            return x, index, target
        y = self.labels(index, torch.from_numpy(target))
        from nuplan.database.utils.pointclouds.lidar import LidarPointCloud
        lidar = (self.blobs/history[-1]['lidar_path']).read_bytes()
        points = LidarPointCloud.from_buffer(io.BytesIO(lidar), 'pcd').points[:3].T
        dep = torch.from_numpy(depth_blocks(points, x['intrinsics'][-1].numpy(), x['camera_to_ego'][-1].numpy()))
        y.update(gt_depth_front=dep[:1], gt_depth_other=dep[1:])
        return x, y


# Same nearest-return convention as V4-L. Exclude the two padded borders before pooling.
def depth_blocks(points, intrinsics, camera_to_ego, dst_hw=(560,960), downsample=16):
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
        valid = (z >= 1.0) & (z < (108. if c == 0 else 60.))
        if not np.any(valid):
            continue
        cam_pts = cam_pts[valid]
        z = z[valid]
        uv = (cam_pts @ intrinsics[c].astype(np.float64).T)
        u = uv[:, 0] / z
        v = uv[:, 1] / z
        in_img = (u >= 0.0) & (u < w_out) & (v >= 4.0) & (v < h_out-4)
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
