"""V4 labels and camera ordering, with a second rectification map only for F0."""
from functools import lru_cache

import cv2
import numpy as np
import torch

from env.e2e.v4_data import V4Dataset
from env.navsim import data


@lru_cache(maxsize=128)
def front_map(k_values, distortion, adjusted, hw):
    # Match grid_sample(align_corners=False): (u2 + .5) / W2 == (u1 + .5) / W1.
    # Start at V4's exact float32 K, including its rounded top crop.
    scale = np.array([[2., 0., .5], [0., 2., .5], [0., 0., 1.]])
    k2 = (scale @ np.asarray(adjusted).reshape(3, 3)).astype(np.float32)
    maps = cv2.initUndistortRectifyMap(np.asarray(k_values).reshape(3, 3),
                                       np.asarray(distortion), None, k2.astype(np.float64),
                                       hw[::-1], cv2.CV_16SC2)
    return k2, maps


def mixed_features(agent, hw):
    x = data.features(agent)
    # Reuse the original seven images and LiDAR supervision grid exactly. The
    # low-resolution F0 image is discarded, never used to form the high-res input.
    x['images'] = x['images'][:, 1:].contiguous()
    base_k = x['intrinsics'][-1].numpy().copy()
    front = np.empty((data.HISTORY, 1, 3, *hw), dtype=np.uint8)
    for t, rig in enumerate(agent.cameras):
        camera = rig.cam_f0
        k2, maps = front_map(tuple(np.ravel(camera.intrinsics)), tuple(np.ravel(camera.distortion)),
                             tuple(x['intrinsics'][t, 0].numpy().ravel()), hw)
        x['intrinsics'][t, 0] = torch.from_numpy(k2)
        front[t, 0] = cv2.remap(camera.image, *maps, cv2.INTER_LINEAR).transpose(2, 0, 1)
    x['front'] = torch.from_numpy(front)
    return x, base_k


class V4ADataset(V4Dataset):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)
        spec = cfg['v4a']
        self.hw = tuple(spec['front_hw'])
        if (spec['front_camera'] != data.CAMERAS[0] or self.hw != (2*data.HEIGHT, 2*data.WIDTH)
                or any(s % 32 for s in self.hw)):
            raise ValueError('V4-A requires F0 at exactly twice V4 resolution')

    def __getitem__(self, index):
        token, history, target = self.record(index)
        if token != self.tokens[index]:
            raise ValueError('V4-A image/label mismatch')
        agent = data.AgentInput.from_scene_dict_list(history, self.blobs, data.HISTORY, data.sensor_config())
        x, base_k = mixed_features(agent, self.hw)
        y = self.labels(index, torch.from_numpy(target))
        y['gt_depth'] = torch.zeros(8, 16, 44)
        if self.load_depth or index in self.depth_subset:
            y['gt_depth'] = torch.from_numpy(data.lidar_depth_blocks(
                self.blobs / history[-1]['lidar_path'], base_k, x['camera_to_ego'][-1].numpy()))
        return x, y
