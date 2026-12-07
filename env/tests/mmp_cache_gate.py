"""Gate 3: full cache statistics and the fixed five plotted scene checks."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from pyquaternion import Quaternion
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion.arcline_path_utils import discretize_lane
from mmdet3d.datasets.indexed_infos import IndexedSerializedInfos
from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry
from env.tests.mmp_gates import ROOT, save


def main():
    torch.set_num_threads(1)
    root = ROOT/'work_dirs/fb_mmp/cache'
    manifest = json.loads((root/'manifest.json').read_text())
    assert manifest['complete'] and manifest['frames'] == 28130
    ps = torch.load(root/'train_pseudo_gt.pt', map_location='cpu', weights_only=False)
    ob = torch.load(root/'train_future_obbs.pt', map_location='cpu', weights_only=False)
    sdf = np.memmap(root/'train_drivable_sdf.dat', mode='r', dtype=np.float16, shape=(28130, 288, 288))
    infos = IndexedSerializedInfos(str(ROOT/'data/nuscenes/bev-next-nuscenes_infos_train.pkl'))
    assert ps['pseudo_trajs'].shape == (28130, 6, 6, 2)
    assert ps['pseudo_valid'].shape == (28130, 6)
    assert ob['boxes'].shape == (28130, 32, 6, 5) and ob['valid_mask'].shape == (28130, 32, 6)
    assert all(infos[i]['token'] == token for i, token in enumerate(manifest['tokens']))
    assert set(ps['sample_weight'].unique().tolist()) <= {1., 3.}
    assert not ps['pseudo_valid'][~ps['has_valid_map']].any()
    tau = float(np.quantile(ps['e_kin'].numpy(), .75))
    assert tau == ps['tau_kin'] == manifest['tau_kin']
    assert torch.equal(ps['sample_weight'], torch.where(ps['e_kin'] >= tau, 3., 1.))
    maps, checked = {}, []
    assert len(manifest['overlay_indexes']) == 5
    for i in manifest['overlay_indexes']:
        info = infos[i]
        valid = torch.tensor(np.asarray(info['gt_ego_fut_masks'])[:6], dtype=torch.bool)[None]
        assert valid.all() and ps['has_valid_map'][i]
        paths = ps['pseudo_trajs'][i, ps['pseudo_valid'][i]][None]
        assert paths.shape[1] > 0
        with torch.no_grad():
            geo = safety_geometry(paths, valid, ob['boxes'][i:i+1], ob['valid_mask'][i:i+1],
                                  torch.from_numpy(np.array(sdf[i:i+1], dtype=np.float32)), ps['has_valid_map'][i:i+1])
        assert geo['nc'].all() and geo['dac'].all(), i
        location = info['map_location']
        if location not in maps:
            m = NuScenesMap(dataroot=str(ROOT/'data/nuscenes'), map_name=location)
            samples = []
            for record in m.lane+m.lane_connector:
                arc = m.arcline_path_3.get(record['token'], [])
                if arc:
                    samples.extend(discretize_lane(arc, resolution_meters=1.))
            samples = np.asarray(samples)
            maps[location] = samples, cKDTree(samples[:, :2])
        samples, tree = maps[location]
        paths = paths[0].numpy()
        delta = np.diff(paths, axis=1, prepend=np.zeros_like(paths[:, :1]))
        step = np.linalg.norm(delta, axis=-1)
        theta = np.arctan2(delta[..., 1], delta[..., 0])
        rot = Quaternion(info['ego2global_rotation']).rotation_matrix
        global_xy = paths @ rot[:2, :2].T+np.asarray(info['ego2global_translation'])[:2]
        _, near = tree.query(global_xy.reshape(-1, 2))
        lane_yaw = samples[near, 2].reshape(len(paths), 6)-np.arctan2(rot[1, 0], rot[0, 0])
        angle = np.arctan2(np.sin(theta-lane_yaw), np.cos(theta-lane_yaw))
        assert ((abs(angle) <= np.pi/3) | (step <= .25)).all(), i
        gt = np.cumsum(info['gt_ego_fut_trajs'], axis=0)[:6]
        expert_distance = np.linalg.norm(paths-gt, axis=-1).mean(-1)
        assert (expert_distance >= 1.).all()
        if len(paths) > 1:
            distances = np.linalg.norm(paths[:, None]-paths[None], axis=-1).mean(-1)
            np.fill_diagonal(distances, np.inf)
            assert (distances >= 1.5).all()
        figure = ROOT/f'figure/fb_mmp/cache_{i}.png'
        assert figure.is_file()
        checked.append(dict(index=i, scene=info['scene_name'], count=len(paths),
                            nc=True, dac=True, lane_direction=True,
                            figure=str(figure.relative_to(ROOT))))
    result = dict(passed=True, frames=28130, tau_kin=tau,
                  extra_pseudo_frame_fraction=float(ps['pseudo_valid'].any(-1).float().mean()),
                  pseudo_mean=float(ps['pseudo_valid'].sum(-1).float().mean()),
                  empty_map_fraction=float((~ps['has_valid_map']).float().mean()),
                  pseudo_count_histogram=torch.bincount(ps['pseudo_valid'].sum(-1), minlength=7).tolist(),
                  checked_overlays=checked)
    save('gate3', result)


if __name__ == '__main__':
    main()
