"""New-model-only inputs. Real poses remain exclusively in label construction."""
from pathlib import Path
import json
import numpy as np
import torch
from pyquaternion import Quaternion
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from .loading import PrepareImageInputs


@PIPELINES.register_module()
class PrepareMMPImageInputs(PrepareImageInputs):
    def get_sensor2ego_transformation(self, cam_info, key_info, cam_name, ego_cam=None):
        cam = cam_info['cams'][cam_name]
        t = torch.eye(4)
        t[:3, :3] = torch.tensor(Quaternion(cam['sensor2ego_rotation']).rotation_matrix)
        t[:3, 3] = torch.tensor(cam['sensor2ego_translation'])
        return t, torch.eye(4)

    def get_sensor_transforms(self, cam_info, cam_name):
        t, _ = self.get_sensor2ego_transformation(cam_info, cam_info, cam_name)
        return t, torch.eye(4)

    def img_transform(self, img, post_rot, post_tran, resize, resize_dims, crop, flip, rotate):
        assert rotate == 0, 'MMP uses the fixed zero-rotation image augmentation'
        scale = torch.tensor(resize_dims)/torch.tensor(img.size)
        result = self.img_transform_core(img, resize_dims, crop, flip, rotate)
        post_rot = torch.diag(scale) @ post_rot
        post_tran = scale*(post_tran+.5)-.5-torch.tensor(crop[:2])
        if flip:
            a = torch.diag(torch.tensor([-1., 1.]))
            post_rot = a @ post_rot
            post_tran = a @ post_tran+torch.tensor([crop[2]-crop[0]-1., 0.])
        return result, post_rot, post_tran


@PIPELINES.register_module()
class LoadMMPLabels:
    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache = None

    def __call__(self, results):
        info = results['curr']
        gt = np.cumsum(np.asarray(info['gt_ego_fut_trajs']), axis=0)[:6].astype(np.float32)
        command = 0 if gt[-1, 1] >= 2 else 1 if gt[-1, 1] <= -2 else 2
        fields = dict(mmp_gt=gt, mmp_valid=np.asarray(info['gt_ego_fut_masks'])[:6].astype(bool),
                      mmp_command=np.array(command, dtype=np.int64))
        if self.cache_dir:
            if self.cache is None:
                root = self.cache_dir
                meta = json.loads((root/'manifest.json').read_text())
                assert meta['complete'] and meta['frames'] == 28130
                pseudo = torch.load(root/'train_pseudo_gt.pt', map_location='cpu', weights_only=False)
                obb = torch.load(root/'train_future_obbs.pt', map_location='cpu', weights_only=False)
                sdf = np.memmap(root/'train_drivable_sdf.dat', mode='r', dtype=np.float16, shape=(28130, 288, 288))
                self.cache = (pseudo, obb, sdf, {t: i for i, t in enumerate(meta['tokens'])})
            pseudo, obb, sdf, index = self.cache
            i = index[info['token']]
            fields.update(mmp_pseudo=pseudo['pseudo_trajs'][i], mmp_pseudo_valid=pseudo['pseudo_valid'][i],
                          mmp_sample_weight=pseudo['sample_weight'][i], mmp_boxes=obb['boxes'][i],
                          mmp_box_valid=obb['valid_mask'][i], mmp_sdf=np.array(sdf[i], dtype=np.float32),
                          mmp_has_map=pseudo['has_valid_map'][i])
        for k, v in fields.items():
            results[k] = DC(torch.as_tensor(v), stack=True, pad_dims=None)
        return results
