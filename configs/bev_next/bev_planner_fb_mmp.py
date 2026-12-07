"""Strict no-Ego FB-BEV + 32 proposals; only this config uses the new pipeline."""
_base_ = ['./bev_planner.py']
custom_imports = dict(imports=[
    'mmdet3d.datasets.pipelines.mmp_loading',
    'mmdet3d.models.fbbev.view_transformation.fb_mmp_projection',
    'mmdet3d.models.fbbev.planner_head.drive_jepa_planner',
    'mmdet3d.models.fbbev.detectors.bev_planner_fb_mmp'], allow_failed_imports=False)
grid_config = dict(x=[-16., 48., .5], y=[-32., 32., .5], z=[-5., 3., 8.], depth=[1., 60., .5])
point_cloud_range = [-16., -32., -5., 48., 32., 3.]
cache_dir = 'work_dirs/fb_mmp/cache'
# Gate 5 at update 100: shared R=0.0403172747; one calibration, 0.2 -> 0.5 (locked).
model = dict(type='BEVPlannerFBMMP', use_depth_supervision=True, do_history=True,
             align_prev_bev=False, with_ego_status=False,
             depth_net=dict(grid_config=grid_config, loss_depth_weight=.5),
             forward_projection=dict(type='MMPForwardProjection', grid_config=grid_config),
             planner_head=dict(_delete_=True, type='DriveJepaStylePlannerHead',
                               anchors_path=cache_dir+'/anchors_32_disp.npy'))
data_config = dict(cams=['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
                   Ncams=6, input_size=(256, 704), src_size=(900, 1600), resize=(.38, .55),
                   rot=(0, 0), flip=True, crop_h=(0., 0.), resize_test=0.)
normalize_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
bda_aug_conf = dict(rot_lim=(0, 0), scale_lim=(1., 1.), flip_dx_ratio=0., flip_dy_ratio=0.)
class_names = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
base_pipeline = [dict(type='PrepareMMPImageInputs', data_config=data_config, normalize_cfg=normalize_cfg),
                 dict(type='LoadAnnotationsBEVDepth', bda_aug_conf=bda_aug_conf, classes=class_names, with_2d_bbox=False),
                 dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5),
                 dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config)]
train_pipeline = [dict(**base_pipeline[0], is_train=True), *base_pipeline[1:],
                  dict(type='LoadMMPLabels', cache_dir=cache_dir),
                  dict(type='DefaultFormatBundle3D', class_names=class_names),
                  dict(type='Collect3D', keys=['img_inputs', 'gt_depth', 'mmp_command', 'mmp_gt', 'mmp_valid',
                                               'mmp_pseudo', 'mmp_pseudo_valid', 'mmp_sample_weight', 'mmp_boxes',
                                               'mmp_box_valid', 'mmp_sdf', 'mmp_has_map'])]
test_pipeline = [*base_pipeline, dict(type='LoadMMPLabels'),
                 dict(type='DefaultFormatBundle3D', class_names=class_names),
                 dict(type='Collect3D', keys=['img_inputs', 'gt_depth', 'mmp_command', 'mmp_gt', 'mmp_valid'])]
data = dict(train=dict(pipeline=train_pipeline),
            val=dict(pipeline=test_pipeline, load_fut_bbox_info=False),
            test=dict(pipeline=test_pipeline, load_fut_bbox_info=False))
# No semantic supervision heads; map and tracking are read only in the offline cache.
