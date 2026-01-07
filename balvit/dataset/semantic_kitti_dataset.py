from copy import deepcopy

import numpy as np
import torch
from scipy.spatial.ckdtree import cKDTree as kdtree
from torch.utils.data import Dataset

from .dataset_utils import (PointCloudDataset, RangeViewDataset,
                            VoxelizedPolarPointCloudDataset, cart2polar)
from .preprocess import InstanceCopyWithRange, RangeMix, augmentor
from .range_view_loader import crop_inputs, mask_rv


# SemanticKITTI-specific range view dataset with instance copy and scale augmentation support
class SemanticKittiRangeViewDataset(RangeViewDataset):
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
        super().__init__(point_cloud_dataset, config, random_mask_rv, is_train, return_uproj, do_augment, class_aware_crop, do_rv_augment, kpconv_k)
        self.instance_copy = False

    def __getitem__(self, index):
        point_cloud_data = self.point_cloud_dataset[index]
        return self.process_convert(point_cloud_data, None, index)

    def process_convert(self, point_cloud_data, augmented_point_cloud_data, index):
        point_cloud = point_cloud_data['point_cloud']
        points_xyz = point_cloud [:, :3]
        sem_label = point_cloud_data['sem_label']
        translations = point_cloud_data['translations']
        num_points = points_xyz.shape[0]
        
        if self.instance_copy and 'mix_points' in augmented_point_cloud_data:
            aug_point_cloud = augmented_point_cloud_data['mix_points']
            aug_sem_label = augmented_point_cloud_data['mix_sem_label']
            aug_points_xyz = aug_point_cloud[:, :3]
            aug_inst = augmented_point_cloud_data['add_inst']
            translations = augmented_point_cloud_data['translations']    
            num_aug_points = aug_points_xyz.shape[0]
            min_num_points = min(num_points, num_aug_points)
        
        scale = None
        crop_params = {}
        if self.is_train:
            width = self.range_view_full_size[1]
            scale = width / self.range_view_full_size[1]
            
            proj_point_cloud, proj_range, proj_idx, proj_mask = self.projector.doProjection(point_cloud, translations, width)
            px, py = self.projector.cached_data['px'], self.projector.cached_data['py']          

            proj_mask_tensor = torch.from_numpy(proj_mask)
            mask = proj_idx > 0
            proj_sem_label = np.zeros((proj_mask.shape[0], proj_mask.shape[1]), dtype=np.float32)
            proj_sem_label[mask] = sem_label[proj_idx[mask]]

            if self.instance_copy and 'mix_points' in augmented_point_cloud_data:
                aug_proj_point_cloud, aug_proj_range, aug_proj_idx, aug_proj_mask = self.projector.doProjection(aug_point_cloud, translations, width)
                aug_px, aug_py = self.projector.cached_data['px'], self.projector.cached_data['py']
                aug_mask = aug_proj_idx > 0
                aug_proj_sem_label = np.zeros((aug_proj_mask.shape[0], aug_proj_mask.shape[1]), dtype=np.float32)
                aug_proj_sem_label[aug_mask] = aug_sem_label[aug_proj_idx[aug_mask]]
                for instance_id in aug_inst:
                    instance_mask = aug_proj_sem_label == instance_id
                    proj_sem_label[instance_mask] = aug_proj_sem_label[instance_mask]
                    proj_point_cloud[instance_mask] = aug_proj_point_cloud[instance_mask]
                    proj_range[instance_mask] = aug_proj_range[instance_mask]
                    proj_mask[instance_mask] = aug_proj_mask[instance_mask]
                    points_mask = aug_sem_label == instance_id
                    points_indices = np.where(points_mask)[0]
                    point_indices_flag = points_indices < min_num_points
                    points_indices = points_indices[point_indices_flag]
                    points_xyz[points_indices] = aug_points_xyz[points_indices]
                    px[points_indices] = aug_px[points_indices]
                    py[points_indices] = aug_py[points_indices]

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
            self.projector.proj_w = self.range_view_full_size[1]


            if self.do_augment:
                aug_history = {}
                proj_tensor, px, py, points_xyz, sem_label, aug_history = self.rv_augmentor.doAugmentation(proj_tensor, px, py, points_xyz, sem_label)
            proj_tensor, px, py, points_xyz, sem_label, crop_params = crop_inputs(
                proj_tensor, px, py, points_xyz, sem_label,
                self.crop_size, center_crop=False, p_hflip=self.proj_p_hflip,
                return_crop_params=True, class_aware_crop=self.class_aware_crop, epoch=self.epoch)
        else:
            proj_point_cloud, proj_range, proj_idx, proj_mask = self.projector.doProjection(point_cloud, translations)
            px, py = self.projector.cached_data['px'], self.projector.cached_data['py']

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

        return output, scale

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

# SemanticKITTI-specific voxelized polar dataset with scale augmentation support
class SemanticKittiVoxelizedPolarDataset(VoxelizedPolarPointCloudDataset):
    def __init__(
            self,
            point_cloud_dataset: PointCloudDataset,
            grid_size,
            max_volume_space,
            min_volume_space,
            is_train=False,
            align_with_rv=False
    ):
        super().__init__(point_cloud_dataset, grid_size, max_volume_space, min_volume_space, align_with_rv)
        self.is_train = is_train

    def process_convert(self, data, scale):
        xyz = data['point_cloud'][:, :3]
        sig =  data['point_cloud'][:, 3]
        sem_label = data['sem_label']
        # Convert coordinate into polar coordinates
        xyz_pol = cart2polar(xyz)
        grid_size = self.grid_size
        if self.is_train:
            grid_size = np.asarray([self.grid_size[0], int(self.grid_size[1] * scale) + 1 , self.grid_size[2]])
            crop_range = self.max_bound - self.min_bound
            intervals = crop_range / (grid_size - 1)
            # Calculate grid indices
            grid_ind = (np.floor((np.clip(xyz_pol, self.min_bound, self.max_bound) - self.min_bound) / intervals)).astype(int)
            k = np.max(grid_ind[:, 1])
            if self.align_with_rv:
                grid_ind[:, 0] = grid_size[0] - 1 - grid_ind[:, 0]

            # Create occupancy grid
            occupancy_grid = np.zeros(grid_size, dtype=bool)
            occupancy_grid[grid_ind[:,0], grid_ind[:,1], grid_ind[:,2]] = True

            # Find max distance index in each angle, height pair
            occupancy_grid_flipped = np.flip(occupancy_grid, axis=0)  # Flip along the first axis
            max_distance_index = np.argmax(occupancy_grid_flipped, axis=0)

            # Calculate max distance (in x)
            max_distance = self.max_bound[0] - intervals[0] * max_distance_index

            # Create voxel position grid
            voxel_position = np.indices(grid_size) * intervals.reshape(-1, 1, 1, 1) + self.min_bound.reshape(-1, 1, 1, 1)

            # Calculate distance feature
            distance_feature = max_distance[..., np.newaxis] - np.transpose(voxel_position[0], (1, 2, 0))
            distance_feature = (distance_feature > 0) * -1.
            distance_feature[grid_ind[:,1], grid_ind[:,2], grid_ind[:,0]] = 1.
            distance_feature = distance_feature.transpose(2, 0, 1)

            # Center data on each voxel for PointNet
            voxel_centers = (grid_ind.astype(np.float32) + 0.5) * self.intervals + self.min_bound
            xyz_wrt_voxel_center = xyz_pol - voxel_centers
            return_xyz = np.concatenate((xyz_wrt_voxel_center, xyz_pol, xyz[:,:2], sig[...,np.newaxis]),axis = 1)
            
        else:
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

        return {
            'xyz': return_xyz,
            'distance': distance_feature,
            'grid_ind': grid_ind,
            'grid_sem_label': sem_label,
            'xyz_org': xyz,
        }, grid_size

class SemanticKittiDataset(Dataset):
    def __init__(
            self,
            point_cloud_dataset: PointCloudDataset,
            config: dict,
            polar_grid_size: tuple,
            random_mask_rv: bool = False,
            max_volume_space: tuple = (50.0, np.pi, 1.5),
            min_volume_space: tuple = (3, -np.pi, -3),
            is_train: bool = True,
            return_uproj: bool = False,
            do_rv_augment: bool = False,
            align_with_rv: bool = False,
            class_aware_crop: bool = False,
            kpconv_k: int = 7
    ):
        self.point_cloud_dataset = point_cloud_dataset
        self.config = config
        self.polar_grid_size = polar_grid_size
        self.is_train = is_train
        self.return_uproj = return_uproj
        self.do_rv_augment = do_rv_augment
        self.kpconv_k = kpconv_k
        self.epoch = 0
        if 'max_volume_space' in self.config:
            max_volume_space = self.config['max_volume_space']
        if 'min_volume_space' in self.config:
            min_volume_space = self.config['min_volume_space']

        self.range_view_dataset = SemanticKittiRangeViewDataset(
            point_cloud_dataset=self.point_cloud_dataset,
            config=self.config,
            is_train=self.is_train,
            return_uproj=self.return_uproj,
            do_augment=self.do_rv_augment,
            class_aware_crop=class_aware_crop,
            random_mask_rv=random_mask_rv,
            do_rv_augment=self.do_rv_augment,
            kpconv_k=self.kpconv_k
        )

        self.polar_bev_dataset = SemanticKittiVoxelizedPolarDataset(
            point_cloud_dataset=self.point_cloud_dataset,
            grid_size=polar_grid_size,
            max_volume_space=max_volume_space,
            min_volume_space=min_volume_space,
            align_with_rv=align_with_rv,
            is_train=self.is_train
        )

        self.dataset = self.range_view_dataset.point_cloud_dataset.dataset
        self.instance_copy = True if 'instance_copy' in self.config['augmentation'] and self.config['augmentation']['instance_copy'] > 0. and self.is_train else False
        self.range_mix = True if self.config['augmentation']['p_rangemix'] > 0. and self.is_train else False
 
        # prerequisite: range view cropping always return full vertical range and not cropped
        bev_angle_diff = round(
            self.range_view_dataset.crop_size[1] / 
            self.range_view_dataset.range_view_full_size[1] * polar_grid_size[1]
        ) 
        self.bev_grid_size = (polar_grid_size[0], bev_angle_diff, polar_grid_size[2])
        self.polar_grid_size = polar_grid_size
        self.random_mask_rv = random_mask_rv
        
        if self.is_train: 
            if self.instance_copy > 0.:
                self.range_view_dataset.instance_copy = self.instance_copy
                self.InstanceCopyAug = InstanceCopyWithRange(p=self.config['augmentation']['instance_copy'])
            if self.range_mix > 0.:
                self.RangeMix = RangeMix(p=self.config['augmentation']['p_rangemix'])

    def __getitem__(self, index):
        point_cloud_data = self.point_cloud_dataset[index]
        augmented_point_cloud = deepcopy(point_cloud_data)
        if self.range_mix:
            point_cloud_data = self.RangeMix.transform(point_cloud_data, self.point_cloud_dataset)
        if self.instance_copy:
            point_cloud_data, augmented_point_cloud = self.InstanceCopyAug.transform(point_cloud_data, index, self.point_cloud_dataset)
        
        
        range_view_data, scale = self.range_view_dataset.process_convert(point_cloud_data, augmented_point_cloud, index)
        polar_bev_data, grid_size = self.polar_bev_dataset.process_convert(augmented_point_cloud, scale)

        if self.is_train:
            rv_crop_params = range_view_data['crop_params']
            rv_offset_x = rv_crop_params['offset_x']
            # slice polar BEV according to range view crop params
            polar_bev_data, full_label = self.create_polar_labels(polar_bev_data,grid_size[:2])
            polar_bev_data = self.crop_bev(polar_bev_data, rv_offset_x, range_view_data['aug_history'])
            polar_bev_data, crop_label = self.create_polar_labels3D(polar_bev_data, self.bev_grid_size)
        assert polar_bev_data['distance'].shape[1] == self.bev_grid_size[1]
        output = range_view_data
        output.update(
            {
                'polar_xyz': torch.from_numpy(polar_bev_data['xyz']).float(),
                'polar_distance': torch.from_numpy(polar_bev_data['distance']).float(),
                'polar_grid_ind': torch.from_numpy(polar_bev_data['grid_ind']).long(),
                'no_points': torch.tensor(polar_bev_data['grid_ind'].shape[0]),
                'polar_xyz_org': torch.from_numpy(polar_bev_data['xyz_org']).float(),
            }
        )
        if self.is_train:
            output['polar_sem_label'] = torch.from_numpy(crop_label).long()

        return output
    
    def __len__(self):
        return len(self.point_cloud_dataset)
    
    def crop_bev(self, polar_bev_data, rv_offset_x=None, rv_aug_history=None):
        if rv_aug_history is not None:
            if rv_aug_history['hflip']:
                polar_bev_data['grid_ind'][:, 1] = self.polar_grid_size[1] - 1 - polar_bev_data['grid_ind'][:, 1]
            if 'rscale' in rv_aug_history:
                rv_offset_x = rv_offset_x // rv_aug_history['rscale']['scale_x']

        start_angle = int(rv_offset_x / self.range_view_dataset.range_view_full_size[1] * self.polar_grid_size[1])
        if start_angle + self.bev_grid_size[1] > self.polar_grid_size[1]:
            start_angle = self.polar_grid_size[1] - self.bev_grid_size[1]


        polar_grid_ind = polar_bev_data['grid_ind']
        polar_mask = (start_angle <= polar_grid_ind[:, 1]) & (polar_grid_ind[:, 1] < start_angle + self.bev_grid_size[1])

        polar_bev_data['xyz'] = polar_bev_data['xyz'][polar_mask]
        polar_bev_data['xyz_org'] = polar_bev_data['xyz_org'][polar_mask]
        polar_bev_data['grid_sem_label'] = polar_bev_data['grid_sem_label'][polar_mask]
        polar_bev_data['distance'] = polar_bev_data['distance'][:, start_angle: start_angle + self.bev_grid_size[1]]
            
        polar_bev_data['grid_ind'] = polar_grid_ind[polar_mask]
        polar_bev_data['grid_ind'][:, 1] -= start_angle

        return polar_bev_data

    def create_polar_labels3D(self, polar_bev_data, size):
        H, W, Z = size
        points = polar_bev_data['grid_ind']  # (N, 3) array with (x, y, z) indices
        labels = polar_bev_data['grid_sem_label']  # (N,) array with semantic labels

        bev_label_grid = np.zeros((H, W, Z), dtype=labels.dtype)  # Initialize BEV grid with background labels

        # Sort points by height (z) in descending order to prioritize topmost points
        sorted_indices = np.argsort(-points[:, 2])  # Negative sign for descending order
        points = points[sorted_indices]
        labels = labels[sorted_indices]

        # Assign labels to the BEV grid
        for (x, y, z), label in zip(points, labels):
            # Ensure indices are within bounds
            if 0 <= x < H and 0 <= y < W and 0 <= z < Z:
                bev_label_grid[x, y, z] = label

        return polar_bev_data, bev_label_grid

    def create_polar_labels(self, polar_bev_data, size):
        H, W = size
        points = polar_bev_data['grid_ind']  # (N, 3) array with (x, y, z) indices
        labels = polar_bev_data['grid_sem_label']  # (N,) array with semantic labels

        bev_label_grid = np.zeros((H, W), dtype=labels.dtype)  # Initialize BEV grid with background labels

        # Sort points by height (z) in descending order
        sorted_indices = np.argsort(-points[:, 2])  # Highest z first
        sorted_points = points[sorted_indices, :2]  # Get only (x, y) indices
        sorted_labels = labels[sorted_indices]  # Corresponding sorted labels

        # Convert (x, y) into 1D indices for fast uniqueness check
        xy_flat_indices = sorted_points[:, 0] * W + sorted_points[:, 1]

        # Find the first occurrence (highest z) for each unique (x, y)
        unique_xy, first_occurrences = np.unique(xy_flat_indices, return_index=True)

        # Retrieve the corresponding (x, y) and label values
        x, y = sorted_points[first_occurrences].T
        selected_labels = sorted_labels[first_occurrences]

        # Apply labels to BEV grid (with boundary checks)
        valid_mask = (x >= 0) & (x < H) & (y >= 0) & (y < W)
        bev_label_grid[x[valid_mask], y[valid_mask]] = selected_labels[valid_mask]

        return polar_bev_data, bev_label_grid

    def set_epoch(self, epoch):
        self.epoch = epoch  # Update epoch externally
        self.range_view_dataset.epoch = epoch  # Update epoch for range view dataset
