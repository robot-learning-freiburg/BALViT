"""
Shared utility functions for dataset modules.

This module contains common helper functions used across multiple dataset implementations
to avoid code duplication.
"""

import os

import cv2
import numpy as np
import torch
from scipy.spatial.ckdtree import cKDTree as kdtree
from torch.utils.data import Dataset

from .preprocess import augmentor, projection
from .range_view_loader import crop_inputs, mask_rv


def cart2polar(input_xyz):
    """
    Transform Cartesian coordinates to polar coordinates.

    Args:
        input_xyz: numpy array of shape (N, 3) with (x, y, z) coordinates

    Returns:
        numpy array of shape (N, 3) with (rho, phi, z) coordinates
    """
    rho = np.sqrt(input_xyz[:, 0]**2 + input_xyz[:, 1]**2)
    phi = -np.arctan2(input_xyz[:, 1], -input_xyz[:, 0])
    return np.stack((rho, phi, input_xyz[:, 2]), axis=1)


def polar2cart(input_xyz_polar):
    """
    Transform polar coordinates to Cartesian coordinates.

    Args:
        input_xyz_polar: numpy array of shape (N, 3) with (rho, phi, z) coordinates

    Returns:
        numpy array of shape (N, 3) with (x, y, z) coordinates
    """
    x = -input_xyz_polar[:, 0] * np.cos(input_xyz_polar[:, 1])
    y = -input_xyz_polar[:, 0] * np.sin(input_xyz_polar[:, 1])
    return np.stack((x, y, input_xyz_polar[:, 2]), axis=1)


class PointCloudDataset(Dataset):
    def __init__(
            self,
            dataset,
            config,
            data_len=-1,
            dataset_skip_step=None,
            do_augment=False,
            use_kpconv=False,
            label_remap=True,
            repeat_factor= 1,
            kpconv_k=7,
    ):
        if data_len > 0 and dataset_skip_step is not None:
            raise ValueError('data_len and dataset_skip_step cannot be used together.')

        self.dataset = dataset
        self.config = config
        self.do_augment = do_augment
        self.use_kpconv = use_kpconv
        self.data_len = data_len
        self.dataset_skip_step = dataset_skip_step
        self.label_remap=label_remap
        self.repeat_factor = repeat_factor
        self.kpconv_k = kpconv_k

        # point cloud augmentations
        self.point_clound_augmentor = (
            self._get_training_point_cloud_augmentor(self.config['augmentation'])
            if self.do_augment else None
        )

    def __getitem__(self, index):
        if self.dataset_skip_step:
            index = (index // self.repeat_factor) * self.dataset_skip_step

        indices = None
        point_cloud, sem_label, _ = self.dataset.loadDataByIndex(index)
        if point_cloud.shape[1] == 5:
            indices = point_cloud[:, 4]
            point_cloud = point_cloud[:, :4]


        points_xyz = point_cloud[:, :3]
        if self.label_remap:
            sem_label = self.dataset.labelMapping(sem_label)

        if self.do_augment:
            point_cloud, sem_label, translations = self.point_clound_augmentor.doAugmentation(point_cloud, sem_label)

        output = {
            'point_cloud': point_cloud,
            'sem_label': sem_label,
            'translations': translations if self.do_augment else [0, 0, 0, 1, 1],
            'indices': indices
        }

        if self.use_kpconv:
            tree = kdtree(points_xyz)
            _, knns = tree.query(points_xyz, k=self.kpconv_k)
            output['knns'] = knns

        return output

    def __len__(self):
        if self.dataset_skip_step:
            return (len(self.dataset) // self.dataset_skip_step) * self.repeat_factor
        elif 0 < self.data_len < len(self.dataset):
            return self.data_len
        else:
            return len(self.dataset)

    def _get_training_point_cloud_augmentor(self, augment_config) -> augmentor.Augmentor:
        augment_params = augmentor.AugmentParams()
        augment_params.setFlipProb(
            p_flipx=augment_config['p_flipx'], p_flipy=augment_config['p_flipy'], p_flipxy=augment_config['p_flipxy'])
        augment_params.setTranslationParams(
            p_transx=augment_config['p_transx'], trans_xmin=augment_config[
                'trans_xmin'], trans_xmax=augment_config['trans_xmax'],
            p_transy=augment_config['p_transy'], trans_ymin=augment_config[
                'trans_ymin'], trans_ymax=augment_config['trans_ymax'],
            p_transz=augment_config['p_transz'], trans_zmin=augment_config[
                'trans_zmin'], trans_zmax=augment_config['trans_zmax'])
        augment_params.setRotationParams(
            p_rot_roll=augment_config['p_rot_roll'], rot_rollmin=augment_config[
                'rot_rollmin'], rot_rollmax=augment_config['rot_rollmax'],
            p_rot_pitch=augment_config['p_rot_pitch'], rot_pitchmin=augment_config[
                'rot_pitchmin'], rot_pitchmax=augment_config['rot_pitchmax'],
            p_rot_yaw=augment_config['p_rot_yaw'], rot_yawmin=augment_config[
                'rot_yawmin'], rot_yawmax=augment_config['rot_yawmax'])

        if 'p_rotation_perturbation' in augment_config:
            augment_params.setOtherParams(augment_config['p_rotation_perturbation'], augment_config['p_jitter'],
                                        augment_config['p_random_drop'])

        if 'p_scale' in augment_config:
            augment_params.setScaleParams(
                p_scale=augment_config['p_scale'],
                scale_min=augment_config['scale_min'],
                scale_max=augment_config['scale_max'])
        if 'p_elastic' in augment_config:
            augment_params.setElasticParams(augment_config['p_elastic'])
        if 'p_noiset' in augment_config:
            augment_params.setNoiseTranslationParams(augment_config['p_noiset'])

        return augmentor.Augmentor(augment_params)


class RangeViewDataset(Dataset):
    def __init__(
            self,
            point_cloud_dataset: PointCloudDataset,
            config: dict,
            random_mask_rv: bool = False,
            is_train: bool = True,
            return_uproj: bool = False,
            do_augment: bool = False,
            class_aware_crop: bool = False,
            do_rv_augment: bool = False,
            kpconv_k: int = 7,
    ):
        self.point_cloud_dataset = point_cloud_dataset
        self.dataset = self.point_cloud_dataset.dataset
        self.config = config
        self.is_train = is_train
        self.return_uproj = return_uproj
        self.do_augment = do_augment
        self.class_aware_crop = class_aware_crop
        self.random_mask_rv = random_mask_rv
        self.do_augment = do_rv_augment or do_augment
        self.kpconv_k = kpconv_k
        self.epoch = 0
        # projection config
        projection_config = self.config['sensor']
        self.range_view_full_size = projection_config['proj_h'], projection_config['proj_w']
        self.scan_proj = projection_config.get('scan_proj', False)
        if self.scan_proj:
            self.projector = projection.ScanProjection(
                proj_h=self.range_view_full_size[0], proj_w=self.range_view_full_size[1],
            )
        else:
            self.projector = projection.RangeProjection(
                fov_up=projection_config['fov_up'], fov_down=projection_config['fov_down'],
                fov_left=projection_config['fov_left'], fov_right=projection_config['fov_right'],
                proj_h=self.range_view_full_size[0], proj_w=self.range_view_full_size[1],
            )

        self.proj_img_mean = torch.tensor(self.config['sensor']['img_mean'], dtype=torch.float)
        self.proj_img_stds = torch.tensor(self.config['sensor']['img_stds'], dtype=torch.float)

        # Range View Image Augmentation
        rv_augment_config = self.config['augmentation']
        self.proj_p_hflip = rv_augment_config.get('p_hflip', 0.0)
        self.rv_augmentor = (
            self._get_training_rv_augmentor(self.config['augmentation'])
            if self.do_augment else None
        )

        if self.is_train:
            self.crop_size = self.config['image_size']
        else:
            self.crop_size = self.config['original_image_size']

    def __getitem__(self, index):
        point_cloud_data = self.point_cloud_dataset[index]
        return self.process_convert(point_cloud_data, index)

    def process_convert(self, point_cloud_data, index):
        point_cloud = point_cloud_data['point_cloud']
        points_xyz = point_cloud [:, :3]
        sem_label = point_cloud_data['sem_label']
        translations = point_cloud_data['translations']
        indices = point_cloud_data['indices']
        proj_point_cloud, proj_range, proj_idx, proj_mask = self.projector.doProjection(point_cloud, translations, indices)
        px, py = self.projector.cached_data['px'], self.projector.cached_data['py']

        # proj_pointcloud: [h, w, 3] - xyz coordinates of the point that corresponds to the pixel
        # proj_range: [h, w] - the range value of the pixel
        # proj_idx: [h, w] - the index of the point (in the pointcloud) that corresponds to the pixel
        # proj_mask: [h, w] - in RV image, if the pixel has corresponding point(s)
        # px: [n] - the x coordinate of the point in the pointcloud
        # py: [n] - the y coordinate of the point in the pointcloud

        proj_mask_tensor = torch.from_numpy(proj_mask)
        mask = proj_idx > 0
        proj_sem_label = np.zeros((proj_mask.shape[0], proj_mask.shape[1]), dtype=np.float32)
        proj_sem_label[mask] = sem_label[proj_idx[mask]]
        proj_sem_label_tensor = torch.from_numpy(proj_sem_label)
        proj_sem_label_tensor = proj_sem_label_tensor * proj_mask_tensor.float()

        proj_range_tensor = torch.from_numpy(proj_range)
        proj_xyz_tensor = torch.from_numpy(proj_point_cloud[..., :3])
        proj_intensity_tensor = torch.from_numpy(proj_point_cloud[..., 3])
        proj_intensity_tensor = proj_intensity_tensor.ne(-1).float() * proj_intensity_tensor

        proj_feature_tensor = torch.cat([
            proj_range_tensor.unsqueeze(0),
            proj_xyz_tensor.permute(2, 0, 1),
            proj_intensity_tensor.unsqueeze(0)],
        dim=0)

        proj_feature_tensor = (proj_feature_tensor - self.proj_img_mean[:, None, None]) / self.proj_img_stds[:, None, None]
        proj_feature_tensor = proj_feature_tensor * proj_mask_tensor.unsqueeze(0).float()
        if "range_z_intensity" in self.config['sensor'] and self.config['sensor']['range_z_intensity']:
            proj_feature_tensor = proj_feature_tensor[[0, 3, 4]]

        proj_tensor = torch.cat([
            proj_feature_tensor,
            proj_sem_label_tensor.unsqueeze(0),
            proj_mask_tensor.float().unsqueeze(0)],
        dim=0)

        label_dim = [proj_feature_tensor.shape[0], proj_feature_tensor.shape[0] + 1]
        crop_params = {}
        if self.is_train:
            # Range augmentations
            if self.do_augment:
                aug_history = {}
                proj_tensor, px, py, points_xyz, sem_label, aug_history = self.rv_augmentor.doAugmentation(proj_tensor, px, py, points_xyz, sem_label)
            proj_tensor, px, py, points_xyz, sem_label, crop_params = crop_inputs(
                proj_tensor, px, py, points_xyz, sem_label,
                self.crop_size, center_crop=False, p_hflip=self.proj_p_hflip,
                return_crop_params=True, class_aware_crop=self.class_aware_crop, epoch=self.epoch)
        else:
            _, h, w = proj_tensor.shape
            # Normalize them to be between -1 and 1.
            px = 2.0 * ((px / w) - 0.5)
            py = 2.0 * ((py / h) - 0.5)

        if self.random_mask_rv:
            proj_tensor = torch.cat((proj_tensor[:proj_feature_tensor.shape[0]], proj_tensor[:proj_feature_tensor.shape[0]], proj_tensor[proj_feature_tensor.shape[0] + 1:]))
            label_dim = [proj_feature_tensor.shape[0], 2*proj_feature_tensor.shape[0]]
            proj_tensor = mask_rv(proj_tensor, label_dim)

        if self.kpconv_k > 0:
            tree = kdtree(points_xyz)
            _, knns = tree.query(points_xyz, k=self.kpconv_k)

        # description of proj_tensor
        # 0: range [h, w]
        # 1: x [h, w]
        # 2: y [h, w]
        # 3: z [h, w]
        # 4: intensity [h, w]
        # 5: sem_label [h, w]
        # 6: mask [h, w]

        output = {
            'input2d': proj_tensor[:label_dim[0]],
            'label2d': proj_tensor[label_dim[0]: label_dim[1]],
            'mask2d': proj_tensor[label_dim[1]],
            'px': torch.from_numpy(px).float(),
            'py': torch.from_numpy(py).float(),
            'points_xyz': torch.from_numpy(points_xyz).float(),
            'knns': torch.from_numpy(knns).long(),
            'labels': torch.from_numpy(sem_label).long(),
            'num_points': points_xyz.shape[0],
            'index': index,
            'crop_params': crop_params,
            'aug_history': aug_history if self.do_augment else None
        }

        if self.return_uproj:
            assert self.is_train is False

            output['range'] = torch.from_numpy(proj_range)
            output['uproj_x'] = torch.from_numpy(self.projector.cached_data['uproj_x_idx']).long()
            output['uproj_y'] = torch.from_numpy(self.projector.cached_data['uproj_y_idx']).long()
            output['uproj_depth'] = torch.from_numpy(self.projector.cached_data['uproj_depth']).float()

        return output

    def __len__(self):
        return len(self.point_cloud_dataset)

    def _get_training_rv_augmentor(self, augment_config) -> augmentor.RangeAugmentor:
        augment_params = augmentor.RangeAugmentParams()
        augment_params.setFlipProb(self.config['augmentation']['p_hflip'])
        augment_params.sefScaleParams(
                p_rscale=augment_config['p_rscale'],
                rscale_min=augment_config['rscale_min'],
                rscale_max=augment_config['rscale_max'])
        if 'p_rjitter' in augment_config:
            augment_params.setJitterProb(augment_config['p_rjitter'])
        return augmentor.RangeAugmentor(augment_params)


# adapted from: https://github.com/edwardzhou130/PolarSeg/blob/master/dataloader/dataset.py, l.160
class VoxelizedPolarPointCloudDataset(Dataset):
    def __init__(
            self,
            point_cloud_dataset: PointCloudDataset,
            grid_size,
            max_volume_space,
            min_volume_space,
            align_with_rv=False
    ):
        self.point_cloud_dataset = point_cloud_dataset
        self.grid_size = np.asarray(grid_size)
        self.max_bound = np.asarray(max_volume_space)
        self.min_bound = np.asarray(min_volume_space)
        self.align_with_rv = align_with_rv
        self.fixed_volume_space = True

        crop_range = self.max_bound - self.min_bound
        self.intervals = crop_range / (self.grid_size - 1)

    def __len__(self):
        return len(self.point_cloud_dataset)

    def __getitem__(self, index):
        data = self.point_cloud_dataset[index]
        return self.process_convert(data)

    def process_convert(self, data):
        xyz = data['point_cloud'][:, :3]
        sig =  data['point_cloud'][:, 3]
        sem_label = data['sem_label']
        # Convert coordinate into polar coordinates
        xyz_pol = cart2polar(xyz)
        # Calculate grid indices
        grid_ind = (np.floor((np.clip(xyz_pol, self.min_bound, self.max_bound) - self.min_bound) / self.intervals)).astype(int)
        if self.align_with_rv:
            grid_ind[:, 0] = self.grid_size[0] - 1 - grid_ind[:, 0]

        # Create occupancy grid
        occupancy_grid = np.zeros(self.grid_size, dtype=bool)
        occupancy_grid[grid_ind[:,0], grid_ind[:,1], grid_ind[:,2]] = True

        # Find max distance index in each angle, height pair
        occupancy_grid_flipped = np.flip(occupancy_grid, axis=0)  # Flip along the first axis
        max_distance_index = np.argmax(occupancy_grid_flipped, axis=0)

        # Calculate max distance (in x)
        max_distance = self.max_bound[0] - self.intervals[0] * max_distance_index

        # Create voxel position grid
        voxel_position = np.indices(self.grid_size) * self.intervals.reshape(-1, 1, 1, 1) + self.min_bound.reshape(-1, 1, 1, 1)

        # Calculate distance feature
        distance_feature = max_distance[..., np.newaxis] - np.transpose(voxel_position[0], (1, 2, 0))
        distance_feature = (distance_feature > 0) * -1.
        distance_feature[grid_ind[:,1], grid_ind[:,2], grid_ind[:,0]] = 1.
        distance_feature = distance_feature.transpose(2, 0, 1)

        # Center data on each voxel for PointNet
        voxel_centers = (grid_ind.astype(np.float32) + 0.5) * self.intervals + self.min_bound
        xyz_wrt_voxel_center = xyz_pol - voxel_centers
        return_xyz = np.concatenate((xyz_wrt_voxel_center, xyz_pol, xyz[:,:2], sig[...,np.newaxis]),axis = 1)
        # 0-2: xyz_wrt_voxel_center
        # 3-5: xyz_pol
        # 6-7: xyz[:, :2]
        # 8: sig

        return {
            'xyz': return_xyz,
            'distance': distance_feature,
            'grid_ind': grid_ind,
            'grid_sem_label': sem_label,
            'xyz_org': xyz,
        }


def rv_bev_collate_kpconv_fn(list_data):
    """
    Custom collate function for PyTorch DataLoader with KPConv support.

    Batches data from range view and BEV datasets, handling both stacked
    tensors (images, masks) and concatenated tensors (points, labels).

    Args:
        list_data: List of dictionaries from dataset __getitem__

    Returns:
        Dictionary with batched tensors
    """
    output = {}
    for key in list_data[0].keys():
        if key in ('input2d', 'mask2d', 'label2d', 'polar_distance', 'no_points', 'polar_sem_label', 'range'):
            output[key] = torch.stack([v[key] for v in list_data], dim=0)
        elif key in ('px', 'py', 'points_xyz', 'knns', 'labels', 'polar_xyz', 'polar_grid_ind', 'polar_xyz_org', 'uproj_x', 'uproj_y', 'uproj_depth'):
            output[key] = torch.cat([v[key] for v in list_data], dim=0)
        elif key in ('num_points', 'index'):
            output[key] = torch.LongTensor([v[key] for v in list_data])
    return output


