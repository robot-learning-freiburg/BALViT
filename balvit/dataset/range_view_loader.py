# Copyright 2022 - Valeo Comfort and Driving Assistance
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
from scipy.spatial.ckdtree import cKDTree as kdtree

from .preprocess import augmentor, projection

class RangeViewLoader(Dataset):
    def __init__(
            self,
            dataset,
            config,
            data_len=-1,
            dataset_skip_step=None,
            is_train=True,
            return_uproj=False,
            use_kpconv=False
    ):
        if data_len > 0 and dataset_skip_step is not None:
            raise ValueError('data_len and dataset_skip_step cannot be used together.')

        self.dataset = dataset
        self.config = config
        self.is_train = is_train
        self.data_len = data_len
        self.dataset_skip_step = dataset_skip_step
        self.return_uproj = return_uproj
        self.use_kpconv = use_kpconv

        augment_params = augmentor.AugmentParams()
        augment_config = self.config['augmentation']

        # Point cloud augmentations
        if self.is_train:
            augment_params.setFlipProb(
                p_flipx=augment_config['p_flipx'], p_flipy=augment_config['p_flipy'])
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
            if 'p_scale' in augment_config:
                augment_params.sefScaleParams(
                    p_scale=augment_config['p_scale'],
                    scale_min=augment_config['scale_min'],
                    scale_max=augment_config['scale_max'])
                print(f'Adding scaling augmentation with range [{augment_params.scale_min}, {augment_params.scale_max}] and probability {augment_params.p_scale}')
            self.augmentor = augmentor.Augmentor(augment_params)
        else:
            self.augmentor = None

        self.proj_p_hflip = augment_config.get('p_hflip', 0.0)
        if self.proj_p_hflip > 0.0:
            print(f'Horizontal flip of range projections with p={self.proj_p_hflip}')

        projection_config = self.config['sensor']
        self.scan_proj = projection_config.get('scan_proj', False)
        if self.scan_proj:
            print('Use scan-based range projection.')
            self.projection = projection.ScanProjection(
                proj_h=projection_config['proj_h'], proj_w=projection_config['proj_w'],
            )
        else:
            self.projection = projection.RangeProjection(
                fov_up=projection_config['fov_up'], fov_down=projection_config['fov_down'],
                fov_left=projection_config['fov_left'], fov_right=projection_config['fov_right'],
                proj_h=projection_config['proj_h'], proj_w=projection_config['proj_w'],
            )
        self.proj_img_mean = torch.tensor(self.config['sensor']['img_mean'], dtype=torch.float)
        self.proj_img_stds = torch.tensor(self.config['sensor']['img_stds'], dtype=torch.float)

        # Image augmentations
        if self.is_train:
            self.crop_size = self.config['image_size']
            self.aug_ops = T.Compose([
                T.RandomCrop(
                    size=(self.config['image_size'][0],
                          self.config['image_size'][1])),
            ])
        else:
            self.crop_size = self.config['original_image_size']
            self.aug_ops = T.Compose([
                T.CenterCrop((self.config['original_image_size'][0],
                              self.config['original_image_size'][1]))
            ])

    def get_item_for_kpconv(self, index):
        '''
        proj_feature_tensor: CxHxW
        proj_sem_label_tensor: HxW
        proj_mask_tensor: HxW
        '''
        pointcloud, sem_label, inst_label = self.dataset.loadDataByIndex(index)
        points_xyz = pointcloud[:, :3]
        sem_label = self.dataset.labelMapping(sem_label)

        if self.is_train and (self.scan_proj is False):
            pointcloud = self.augmentor.doAugmentation(pointcloud)  # n, 4
        proj_pointcloud, proj_range, proj_idx, proj_mask = self.projection.doProjection(pointcloud)
        px, py = self.projection.cached_data['px'], self.projection.cached_data['py']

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
        proj_xyz_tensor = torch.from_numpy(proj_pointcloud[..., :3])
        proj_intensity_tensor = torch.from_numpy(proj_pointcloud[..., 3])
        proj_intensity_tensor = proj_intensity_tensor.ne(-1).float() * proj_intensity_tensor
        proj_feature_tensor = torch.cat(
            [proj_range_tensor.unsqueeze(0), proj_xyz_tensor.permute(2, 0, 1), proj_intensity_tensor.unsqueeze(0)], 0)

        proj_feature_tensor = (proj_feature_tensor - self.proj_img_mean[:, None, None]) / self.proj_img_stds[:, None, None]
        proj_feature_tensor = proj_feature_tensor * proj_mask_tensor.unsqueeze(0).float()

        proj_tensor = torch.cat(
            (proj_feature_tensor,
            proj_sem_label_tensor.unsqueeze(0),
            proj_mask_tensor.float().unsqueeze(0)), dim=0)

        if self.is_train:
            proj_tensor, px, py, points_xyz, sem_label = crop_inputs(
                proj_tensor, px, py, points_xyz, sem_label,
                self.crop_size, center_crop=False, p_hflip=self.proj_p_hflip)
        else:
            _, h, w = proj_tensor.shape

            # Normalize them to be between -1 and 1.
            px = 2.0 * ((px / w) - 0.5)
            py = 2.0 * ((py / h) - 0.5)

        tree = kdtree(points_xyz)
        _, knns = tree.query(points_xyz, k=7)

        # description of proj_tensor
        # 0: range [h, w]
        # 1: x [h, w]
        # 2: y [h, w]
        # 3: z [h, w]
        # 4: intensity [h, w]
        # 5: sem_label [h, w]
        # 6: mask [h, w]

        output = {
            'input2d': proj_tensor[:5],
            'label2d': proj_tensor[5],
            'mask2d': proj_tensor[6],
            'px': torch.from_numpy(px).float(),
            'py': torch.from_numpy(py).float(),
            'points_xyz': torch.from_numpy(points_xyz).float(),
            'knns': torch.from_numpy(knns).long(),
            'labels': torch.from_numpy(sem_label).long(),
            'num_points': points_xyz.shape[0],
            'index': index,
        }

        if self.return_uproj:
            assert self.is_train is False

            output['range'] = torch.from_numpy(proj_range)
            output['uproj_x'] = torch.from_numpy(self.projection.cached_data['uproj_x_idx']).long()
            output['uproj_y'] = torch.from_numpy(self.projection.cached_data['uproj_y_idx']).long()
            output['uproj_depth'] = torch.from_numpy(self.projection.cached_data['uproj_depth']).float()

        return output


    def __getitem__(self, index):
        '''
        proj_feature_tensor: CxHxW
        proj_sem_label_tensor: HxW
        proj_mask_tensor: HxW
        '''
        if self.dataset_skip_step:
            index *= self.dataset_skip_step

        if self.use_kpconv:
            return self.get_item_for_kpconv(index)  
        else:
            NotImplementedError

        # pointcloud, sem_label, inst_label = self.dataset.loadDataByIndex(index)
        # if self.is_train:
        #     pointcloud = self.augmentor.doAugmentation(pointcloud)  # n, 4
        # proj_pointcloud, proj_range, proj_idx, proj_mask = self.projection.doProjection(pointcloud)

        # proj_mask_tensor = torch.from_numpy(proj_mask)
        # mask = proj_idx > 0
        # proj_sem_label = np.zeros((proj_mask.shape[0], proj_mask.shape[1]), dtype=np.float32)
        # proj_sem_label[mask] = self.dataset.labelMapping(sem_label[proj_idx[mask]])
        # proj_sem_label_tensor = torch.from_numpy(proj_sem_label)
        # proj_sem_label_tensor = proj_sem_label_tensor * proj_mask_tensor.float()

        # proj_range_tensor = torch.from_numpy(proj_range)
        # proj_xyz_tensor = torch.from_numpy(proj_pointcloud[..., :3])
        # proj_intensity_tensor = torch.from_numpy(proj_pointcloud[..., 3])
        # proj_intensity_tensor = proj_intensity_tensor.ne(-1).float() * proj_intensity_tensor
        # proj_feature_tensor = torch.cat(
        #     [proj_range_tensor.unsqueeze(0), proj_xyz_tensor.permute(2, 0, 1), proj_intensity_tensor.unsqueeze(0)], 0)

        # proj_feature_tensor = (proj_feature_tensor - self.proj_img_mean[:, None, None]) / self.proj_img_stds[:, None,
        #                                                                                   None]
        # proj_feature_tensor = proj_feature_tensor * proj_mask_tensor.unsqueeze(0).float()

        # if self.return_uproj:
        #     sem_label = self.dataset.labelMapping(sem_label)
        #     sem_label = torch.from_numpy(sem_label).long()

        #     uproj_x_tensor = torch.from_numpy(self.projection.cached_data['uproj_x_idx']).long()
        #     uproj_y_tensor = torch.from_numpy(self.projection.cached_data['uproj_y_idx']).long()
        #     uproj_depth_tensor = torch.from_numpy(self.projection.cached_data['uproj_depth']).float()

        #     return proj_feature_tensor, proj_sem_label_tensor, proj_mask_tensor, torch.from_numpy(
        #         proj_range), uproj_x_tensor, uproj_y_tensor, uproj_depth_tensor, sem_label
        # else:
        #     proj_tensor = torch.cat(
        #         (proj_feature_tensor,
        #         proj_sem_label_tensor.unsqueeze(0),
        #         proj_mask_tensor.float().unsqueeze(0)), dim=0)

        #     # Data augmentation
        #     proj_tensor = self.aug_ops(proj_tensor)

        #     return proj_tensor[0:5], proj_tensor[5], proj_tensor[6]

    def __len__(self):
        if self.dataset_skip_step:
            return len(self.dataset) // self.dataset_skip_step
        elif 0 < self.data_len < len(self.dataset):
            return self.data_len
        else:
            return len(self.dataset)


def count_num_of_valid_points(py, px, offset_y, offset_x, h, w):
    py = (py - offset_y) / h
    px = (px - offset_x) / w
    valid = (px >= 0) & (px <= 1) & (py >= 0) & (py <= 1)
    return valid.astype('float64').sum()


def count_num_of_valid_labels(labels):
    return (labels >= 0).sum()


def crop_inputs(proj_tensor, px, py, points_xyz, labels, crop_size, center_crop=False, p_hflip=0.0, return_crop_params=False, init_crop_params=None, class_aware_crop=False, epoch=0, epoch_threshold=0):
    MAX_ITERS_UNTIL_FINDING_VALID_LABELS = 3

    rare_classes = [2, 3, 5, 6, 7, 8, 10, 12]
    thing_classes = [4, 19, 14, 10]
    has_rare_class = False
    has_thing_class = False
    
    if class_aware_crop:
        label_gt = proj_tensor[-2].flatten().numpy().tolist()
        label_set = set(label_gt)
        has_rare_class = any(label in label_set for label in rare_classes)
        has_thing_class = any(label in label_set for label in thing_classes)
    
    for iter_i in range(MAX_ITERS_UNTIL_FINDING_VALID_LABELS):
        _, th, tw = proj_tensor.shape
        if center_crop or (th==crop_size[0] and tw==crop_size[1]):
            _, h, w = proj_tensor.shape
            assert h == crop_size[0] and w == crop_size[1]
            offset_y, offset_x = 0, 0
        elif init_crop_params is not None:
            w = init_crop_params["w"]
            h = init_crop_params["h"]
            if init_crop_params["reverse"]:
                init_crop_params["offset_x"] = min((init_crop_params["offset_x"] + 0.5 * tw) % tw, tw - w + 1)
            offset_x = torch.randint(max(0, int(init_crop_params["offset_x"] - (crop_size[1] // 3))), min(int(init_crop_params["offset_x"] + (crop_size[1] // 3)), tw - w + 1), size=(1,)).item()
            offset_y = torch.randint(max(0, init_crop_params["offset_y"] - (crop_size[0] // 3)), min(init_crop_params["offset_y"] + (crop_size[0] // 3), th - h + 1), size=(1,)).item()
        else:
            # MIN_NUM_POINTS = 1
            MIN_NUM_POINTS = 2000
            NUM_ITERS = 10
            
            if (has_rare_class or has_thing_class) and random.uniform(0, 1) < 0.5 and epoch > epoch_threshold:
                class_list = rare_classes if (has_rare_class and random.uniform(0, 1) < 0.5) else thing_classes 
                class_positions = torch.nonzero(torch.isin(proj_tensor[-2], torch.tensor(class_list)),  as_tuple=True)
                random_idx = torch.randint(0, len(class_positions[0]), (1,)).item()            
                center_y = class_positions[0][random_idx] + random.randint(-crop_size[0] // 2, crop_size[0] // 2)
                center_x = class_positions[1][random_idx] + random.randint(-crop_size[0] // 2, crop_size[0] // 2)
                offset_y = max(0, min(th - crop_size[0], center_y - crop_size[0] // 2))
                offset_x = max(0, min(tw - crop_size[1], center_x - crop_size[1] // 2))
                offset_x, offset_y = int(offset_x), int(offset_y)
                h, w = crop_size

            else:
                for _ in range(NUM_ITERS):
                    offset_y, offset_x, h, w = T.RandomCrop.get_params(proj_tensor, crop_size)

                    num_valid_points = count_num_of_valid_points(py, px, offset_y, offset_x, h, w)
                    if num_valid_points > MIN_NUM_POINTS:
                        break

                    # Debug, disable printing
                    # print(f'num_valid_points = {num_valid_points}')

                # Debug
                if num_valid_points < MIN_NUM_POINTS:
                    print(f"Couldn't find enough valid points, {num_valid_points}/{MIN_NUM_POINTS} found")

                assert h == crop_size[0] and w == crop_size[1]
                
        proj_tensor = TF.crop(proj_tensor, offset_y, offset_x, h, w)
        # visualize_range_projection(proj_tensor[0], 'output_debug/crop_proj_range.png')
        # visualize_range_labels(proj_tensor[3], 'output_debug/crop_proj_labels.png')
        py = (py - offset_y) / h
        px = (px - offset_x) / w
        valid = (px >= 0) & (px <= 1) & (py >= 0) & (py <= 1)

        filtered_labels = labels[valid]
        
        if count_num_of_valid_labels(filtered_labels) == 0:
            # print("Found no valid labels (all zeros), retrying...")
            # skip the following
            if iter_i == MAX_ITERS_UNTIL_FINDING_VALID_LABELS - 1:
                print(f"Couldn't find valid labels - np.unique(labels): {np.unique(labels)}")
            else:
                continue

        labels = filtered_labels
        px = px[valid]
        py = py[valid]
        points_xyz = points_xyz[valid, :]
        px = 2.0 * (px - 0.5)
        py = 2.0 * (py - 0.5)

        crop_params = {
            "offset_x": offset_x,
            "offset_y": offset_y,
            "h": h,
            "w": w,
        }  

        if return_crop_params:
            return proj_tensor, px, py, points_xyz, labels, crop_params
        else:
            return proj_tensor, px, py, points_xyz, labels

    # Changing the raise error to a print statement, and return a random crop because with augmentations, it is possible that the crop is not valid
    print(f"Couldn't find valid labels - np.unique(labels): {np.unique(labels)}")



def custom_collate_kpconv_fn(list_data):
    output = {}
    for key in list_data[0].keys():
        if key in ('input2d', 'mask2d', 'label2d'):
            output[key] = torch.stack([v[key] for v in list_data], dim=0)
        elif key in ('px', 'py', 'points_xyz', 'knns', 'labels'):
            output[key] = torch.cat([v[key] for v in list_data], dim=0)
        elif key in ('num_points', 'index'):
            output[key] = torch.LongTensor([v[key] for v in list_data])
    return output


def visualize_range_projection(proj_range, file_name = None):
    import os
    import cv2
    if file_name is None:
        debug_folder = "output_debug"
        os.makedirs(debug_folder, exist_ok=True)
        file_name= os.path.join(debug_folder, 'proj_range.png')
    if isinstance(proj_range, torch.Tensor):
        proj_range = proj_range.numpy()
        
    proj_range_norm = (proj_range - proj_range.min()) / (proj_range.max() - proj_range.min())
    proj_range_color = cv2.applyColorMap((proj_range_norm* 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(file_name, proj_range_color)

def visualize_range_labels(proj_label, file_name = None):
    import os
    import cv2
    color_map_inv = {
        0: [255, 255, 255],  # [0, 0, 0]
        1: [0, 0, 255],
        2: [245, 150, 100],
        3: [245, 230, 100],
        4: [250, 80, 100],
        5: [150, 60, 30],
        6: [255, 0, 0],
        7: [180, 30, 80],
        8: [30, 30, 255],
        9: [200, 40, 255],
        10: [90, 30, 150],
        11: [255, 0, 255],
        12: [255, 150, 255],
        13: [75, 0, 75],
        14: [75, 0, 175],
        15: [0, 200, 255],
        16: [50, 120, 255],
        17: [0, 150, 255],
        18: [170, 255, 150],
        19: [0, 175, 0]
    }
    if file_name is None:
        debug_folder = "output_debug"
        os.makedirs(debug_folder, exist_ok=True)
        file_name= os.path.join(debug_folder, 'proj_label.png')
    if isinstance(proj_label, torch.Tensor):
        proj_label = proj_label.numpy()
    proj_label_color = np.zeros((proj_label.shape[0], proj_label.shape[1], 3), dtype=np.uint8)
    for k, v in color_map_inv.items():
        proj_label_color[proj_label == k] = v[::-1]
    cv2.imwrite(file_name, proj_label_color)


def mask_rv(proj_tensor, label_dim):
    _, h,w = proj_tensor.shape
    mask = True

    if mask:
        mask = (torch.rand(h // 16, w // 16) > 0.7).int()
        mask = torch.nn.functional.interpolate(mask.unsqueeze(0).unsqueeze(1).float(), size=(h,w), mode='nearest')[0,0].bool()
        proj_tensor[:label_dim[0], mask] = 0

        original_label = proj_tensor[label_dim[0]: label_dim[1], mask].clone()
        proj_tensor[label_dim[0]: label_dim[1]] = 80085
        proj_tensor[label_dim[0]: label_dim[1], mask] = original_label
    else:

        max_area = (h * w) // 4

        # Random area (at least 1px, at most max_area)
        box_area = torch.randint(30, max_area, (1,)).item()

        # Random aspect ratio between 0.5 and 2 (to avoid extreme shapes)
        aspect_ratio = torch.rand(1).item() + 1.5  # Range [0.5, 2.0]

        # Compute width and height from area and aspect ratio
        box_width = min(int((box_area * aspect_ratio) ** 0.5), w)
        box_height = min(int((box_area / aspect_ratio) ** 0.5), h)

        # Random center point
        center_x = torch.randint(box_width // 2, w - box_width // 2 + 1, (1,)).item()
        center_y = torch.randint(box_height // 2, h - box_height // 2 + 1, (1,)).item()

        # Compute top-left (x1, y1) and bottom-right (x2, y2) coordinates
        x1 = max(0, center_x - box_width // 2)
        y1 = max(0, center_y - box_height // 2)
        x2 = min(w, x1 + box_width)
        y2 = min(w, y1 + box_height)

        proj_tensor[:label_dim[0], y1:y2, x1:x2] = 0

        original_label = proj_tensor[label_dim[0]: label_dim[1], y1:y2, x1:x2].clone()
        proj_tensor[label_dim[0]: label_dim[1]] = 80085
        proj_tensor[label_dim[0]: label_dim[1], y1:y2, x1:x2] = original_label

    return proj_tensor
