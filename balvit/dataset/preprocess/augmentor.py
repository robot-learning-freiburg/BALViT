import numpy as np
import scipy
from scipy.spatial.transform import Rotation as R
import random
import torch
from copy import deepcopy

class AugmentParams(object):
    '''
    Adapted from Z. Zhuang et al. https://github.com/ICEORY/PMF
    '''

    def __init__(self, p_flipx=0., p_flipy=0., p_flipxy=0.,
                 p_transx=0., trans_xmin=0., trans_xmax=0.,
                 p_transy=0., trans_ymin=0., trans_ymax=0.,
                 p_transz=0., trans_zmin=0., trans_zmax=0.,
                 p_rot_roll=0., rot_rollmin=0., rot_rollmax=0.,
                 p_rot_pitch=0., rot_pitchmin=0, rot_pitchmax=0.,
                 p_rot_yaw=0., rot_yawmin=0., rot_yawmax=0.,
                 p_scale=0., scale_min=1.0, scale_max=1.0,
                 p_rotation_perturbation=0., p_jitter=0., p_random_drop=0.,
                 p_elastic=0., p_noiset=0.):
        
        self.p_flipx = p_flipx
        self.p_flipy = p_flipy
        self.p_flipxy = p_flipxy

        self.p_transx = p_transx
        self.trans_xmin = trans_xmin
        self.trans_xmax = trans_xmax

        self.p_transy = p_transy
        self.trans_ymin = trans_ymin
        self.trans_ymax = trans_ymax

        self.p_transz = p_transz
        self.trans_zmin = trans_zmin
        self.trans_zmax = trans_zmax

        self.p_rot_roll = p_rot_roll
        self.rot_rollmin = rot_rollmin
        self.rot_rollmax = rot_rollmax

        self.p_rot_pitch = p_rot_pitch
        self.rot_pitchmin = rot_pitchmin
        self.rot_pitchmax = rot_pitchmax

        self.p_rot_yaw = p_rot_yaw
        self.rot_yawmin = rot_yawmin
        self.rot_yawmax = rot_yawmax

        self.p_scale = p_scale
        self.scale_min = scale_min
        self.scale_max = scale_max
        
        self.p_rotation_perturbation = p_rotation_perturbation
        self.p_jitter = p_jitter
        self.p_random_drop = p_random_drop
        
        self.p_elastic = p_elastic
        self.p_noise_translation = p_noiset

    def setScaleParams(self, p_scale, scale_min, scale_max):
        self.p_scale = p_scale
        self.scale_min = scale_min
        self.scale_max = scale_max

    def setFlipProb(self, p_flipx, p_flipy, p_flipxy):
        self.p_flipx = p_flipx
        self.p_flipy = p_flipy
        self.p_flipxy = p_flipxy

    def setTranslationParams(self,
                           p_transx=0., trans_xmin=0., trans_xmax=0.,
                           p_transy=0., trans_ymin=0., trans_ymax=0.,
                           p_transz=0., trans_zmin=0., trans_zmax=0.):
        self.p_transx = p_transx
        self.trans_xmin = trans_xmin
        self.trans_xmax = trans_xmax

        self.p_transy = p_transy
        self.trans_ymin = trans_ymin
        self.trans_ymax = trans_ymax

        self.p_transz = p_transz
        self.trans_zmin = trans_zmin
        self.trans_zmax = trans_zmax

    def setRotationParams(self,
                        p_rot_roll=0., rot_rollmin=0., rot_rollmax=0.,
                        p_rot_pitch=0., rot_pitchmin=0, rot_pitchmax=0.,
                        p_rot_yaw=0., rot_yawmin=0., rot_yawmax=0.):

        self.p_rot_roll = p_rot_roll
        self.rot_rollmin = rot_rollmin
        self.rot_rollmax = rot_rollmax

        self.p_rot_pitch = p_rot_pitch
        self.rot_pitchmin = rot_pitchmin
        self.rot_pitchmax = rot_pitchmax

        self.p_rot_yaw = p_rot_yaw
        self.rot_yawmin = rot_yawmin
        self.rot_yawmax = rot_yawmax

    def setOtherParams(self, p_rotation_perturbation=0., p_jitter=0., p_random_drop=0.):
        self.p_rotation_perturbation = p_rotation_perturbation
        self.p_jitter = p_jitter
        self.p_random_drop = p_random_drop
    def setElasticParams(self,
                        p_elastic=0.):
        self.p_elastic = p_elastic

    def setNoiseTranslationParams(self,
                        p_noiset=0.):
        self.p_noise_translation = p_noiset

    def __str__(self):
        print('=== Augmentor parameters ===')
        print('p_flipx: {}, p_flipy: {}'.format(self.p_flipx, self.p_flipy))
        print('p_transx: {}, p_transxmin: {}, p_transxmax: {}'.format(
            self.p_transx, self.trans_xmin, self.trans_xmax))
        print('p_transy: {}, p_transymin: {}, p_transymax: {}'.format(
            self.p_transy, self.trans_ymin, self.trans_ymax))
        print('p_transz: {}, p_transzmin: {}, p_transzmax: {}'.format(
            self.p_transz, self.trans_zmin, self.trans_zmax))
        print('p_rotroll: {}, rot_rollmin: {}, rot_rollmax: {}'.format(
            self.p_rot_roll, self.rot_rollmin, self.rot_rollmax))
        print('p_rotpitch: {}, rot_pitchmin: {}, rot_pitchmax: {}'.format(
            self.p_rot_pitch, self.rot_pitchmin, self.rot_pitchmax))
        print('p_rotyaw: {}, rot_yawmin: {}, rot_yawmax: {}'.format(
            self.p_rot_yaw, self.rot_yawmin, self.rot_yawmax))
        print('p_scale: {}, scale_min: {}, scale_max: {}'.format(
            self.p_scale, self.scale_min, self.scale_max))

class Augmentor(object):
    def __init__(self, params: AugmentParams):
        self.parmas = params

    @staticmethod
    def flipX(pointcloud: np.ndarray):
        pointcloud[:, 0] = -pointcloud[:, 0]
        return pointcloud

    @staticmethod
    def flipY(pointcloud: np.ndarray):
        pointcloud[:, 1] = -pointcloud[:, 1]
        return pointcloud

    @staticmethod
    def flipXY(pointcloud: np.ndarray):
        pointcloud[:, 1] = -pointcloud[:, 1]
        pointcloud[:, 0] = -pointcloud[:, 0]
        return pointcloud

    @staticmethod
    def translation(pointcloud: np.ndarray, x: float, y: float, z: float):
        pointcloud[:, 0] += x
        pointcloud[:, 1] += y
        pointcloud[:, 2] += z
        return pointcloud

    @staticmethod
    def rotation(pointcloud: np.ndarray, roll: float, pitch: float, yaw: float, degrees=True):
        rot_matrix = R.from_euler(
            'zyx', [yaw, pitch, roll], degrees=degrees).as_matrix()
        pointcloud[:, :3] = np.matmul(pointcloud[:, :3], rot_matrix.T)
        return pointcloud

    @staticmethod
    def randomRotation(pointcloud: np.ndarray):
        rot_matrix = R.random(random_state=1234).as_matrix()
        pointcloud[:, :3] = np.matmul(pointcloud[:, :3], rot_matrix.T)
        return pointcloud

    @staticmethod
    def scale_cloud(pointcloud: np.ndarray, scale_min: float, scale_max: float):
        pointcloud = pointcloud * np.random.uniform(scale_min, scale_max)
        return pointcloud

    @staticmethod
    def rotate_perturbation_point_cloud(pointcloud: np.ndarray, angle_sigma=0.06, angle_clip=0.18):
        rotated_data = np.zeros(pointcloud.shape, dtype=np.float32)
        angle = np.clip(angle_sigma*np.random.randn(3), -angle_clip, angle_clip)
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(angle[0]), -np.sin(angle[0])],
                       [0, np.sin(angle[0]), np.cos(angle[0])]])
        Ry = np.array([[np.cos(angle[1]), 0, np.sin(angle[1])],
                       [0, 1, 0],
                       [-np.sin(angle[1]), 0, np.cos(angle[1])]])
        Rz = np.array([[np.cos(angle[2]), -np.sin(angle[2]), 0],
                       [np.sin(angle[2]), np.cos(angle[2]), 0],
                       [0, 0, 1]])
        R = np.dot(Rz, np.dot(Ry, Rx))
        rotated_data[:, 0:3] = np.dot(pointcloud[:, 0:3], R)
        return rotated_data
    
    @staticmethod
    def jitter_point_cloud(pointcloud: np.ndarray, sigma=0.01, clip=0.05):
        N, C = pointcloud.shape
        jittered_data = np.clip(sigma * np.random.randn(N, C), -1*clip, clip)
        pointcloud = pointcloud + jittered_data
        return pointcloud
    
    @staticmethod
    def random_drop_point_cloud(pointcloud: np.ndarray, labels: np.ndarray):
        range_xyz = np.max(pointcloud[:, :3], axis=0) - np.min(pointcloud[:, :3], axis=0)
        crop_range = np.random.uniform(0.1, 0.15)
        new_range = range_xyz * crop_range / 2.0
        sample_center =  pointcloud[np.random.choice(pointcloud.shape[0]), :3]
        max_xyz = sample_center + new_range
        min_xyz = sample_center - new_range
        upper_idx = np.sum((pointcloud[:, :3] < max_xyz).astype(int), axis=1) == 3
        lower_idx = np.sum((pointcloud[:, :3] > min_xyz).astype(int), axis=1) == 3       
        new_pointidx = ~((upper_idx) & (lower_idx))
        return pointcloud[new_pointidx], labels[new_pointidx]
    
    def random_point_dropout(self, pointcloud: np.ndarray, max_dropout_ratio=0.875):
        dropout_ratio = np.random.random() * max_dropout_ratio
        drop_idx = np.where(np.random.random((pointcloud.shape[0])) < dropout_ratio)
        if len(drop_idx) > 0:
            pointcloud[drop_idx] = pointcloud[0]
        return pointcloud
        

    def noise_translation(pointcloud: np.ndarray, trans_std=[0.1, 0.1, 0.1]):
        noise_translate = np.array([np.random.normal(0, trans_std[0], 1),
                                        np.random.normal(0, trans_std[1], 1),
                                        np.random.normal(0, trans_std[2], 1)]).T
        pointcloud[:, 0:3] += noise_translate
        return pointcloud

    @staticmethod
    def elastic_aug(pointcloud: np.ndarray, elastic_gran=[0.12, 0.4], elastic_mag=[0.8, 3.2]):
        pointcloud[:, 0:3] = elastic(pointcloud[:, 0:3], elastic_gran[0], elastic_mag[0])
        pointcloud[:, 0:3] = elastic(pointcloud[:, 0:3], elastic_gran[1], elastic_mag[1])
        return pointcloud

    def doAugmentation(self, pointcloud, labels):
        # rotation
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_rot_roll:
            rot_roll = random.uniform(
                self.parmas.rot_rollmin, self.parmas.rot_rollmax)
        else:
            rot_roll = 0
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_rot_pitch:
            rot_pitch = random.uniform(
                self.parmas.rot_pitchmin, self.parmas.rot_pitchmax)
        else:
            rot_pitch = 0
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_rot_yaw:
            rot_yaw = random.uniform(
                self.parmas.rot_yawmin, self.parmas.rot_yawmax)
        else:
            rot_yaw = 0
        pointcloud = self.rotation(pointcloud, rot_roll, rot_pitch, rot_yaw)

        rand = random.uniform(0, 1)
        if rand < self.parmas.p_rotation_perturbation:
            pointcloud = self.rotate_perturbation_point_cloud(pointcloud)

        # scale augment
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_scale:
            pointcloud = self.scale_cloud(pointcloud, self.parmas.scale_min, self.parmas.scale_max)
        
        # flip augment
        fx = 1
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_flipx:
            pointcloud = self.flipX(pointcloud)
            fx = -1
            
        rand = random.uniform(0, 1)
        fy = 1
        if rand < self.parmas.p_flipy:
            pointcloud = self.flipY(pointcloud)
            fy = -1
                
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_flipxy:
            pointcloud = self.flipXY(pointcloud)
        
        # jitter augment
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_jitter:
            pointcloud = self.jitter_point_cloud(pointcloud)
        
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_random_drop:
            pointcloud, labels = self.random_drop_point_cloud(pointcloud, labels)
            
        # translation
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_transx:
            trans_x = random.uniform(
                self.parmas.trans_xmin, self.parmas.trans_xmax)
        else:
            trans_x = 0
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_transy:
            trans_y = random.uniform(
                self.parmas.trans_ymin, self.parmas.trans_ymax)
        else:
            trans_y = 0
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_transz:
            trans_z = random.uniform(
                self.parmas.trans_zmin, self.parmas.trans_zmax)
        else:
            trans_z = 0
        pointcloud = self.translation(pointcloud, trans_x, trans_y, trans_z)

        # elastic aug
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_elastic:
             pointcloud = self.elastic_aug(pointcloud)

        # noise translation
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_noise_translation:
            pointcloud = self.noise_translation(pointcloud)

        return pointcloud, labels, [trans_x, trans_y, trans_z, fx, fy]



def flipXY(pointcloud: np.ndarray):
    pointcloud[:, 1] = -pointcloud[:, 1]
    pointcloud[:, 0] = -pointcloud[:, 0]
    return pointcloud


def translation(pointcloud: np.ndarray, x: float, y: float, z: float):
    pointcloud[:, 0] += x
    pointcloud[:, 1] += y
    pointcloud[:, 2] += z
    return pointcloud

def rotation(pointcloud: np.ndarray, roll: float, pitch: float, yaw: float, degrees=True):
    rot_matrix = R.from_euler(
        'zyx', [yaw, pitch, roll], degrees=degrees).as_matrix()
    pointcloud[:, :3] = np.matmul(pointcloud[:, :3], rot_matrix.T)
    return pointcloud


def randomRotation(pointcloud: np.ndarray):
    rot_matrix = R.random(random_state=1234).as_matrix()
    pointcloud[:, :3] = np.matmul(pointcloud[:, :3], rot_matrix.T)
    return pointcloud


def scale_cloud(pointcloud: np.ndarray, scale_min: float, scale_max: float):
    pointcloud = pointcloud * np.random.uniform(scale_min, scale_max)
    return pointcloud

class InstanceCopy(object):

    def __init__(self,
                 instance_classes = [2, 3, 4, 5, 6, 7, 8, 12],
                 p: float = 1.0) -> None:
        self.instance_classes = instance_classes
        self.prob = p

    def copy_instance(self, xyz1, label1, xyz2, label2) -> dict:
        points = xyz1
        pts_semantic_mask = label1

        mix_points = xyz2
        mix_pts_semantic_mask = label2
                    
        concat_points = [points]
        concat_pts_semantic_mask = [pts_semantic_mask]
        for instance_class in self.instance_classes:
            mix_idx = mix_pts_semantic_mask == instance_class
            concat_points.append(mix_points[mix_idx])
            concat_pts_semantic_mask.append(mix_pts_semantic_mask[mix_idx])
        points = np.concatenate(concat_points, axis=0)
        pts_semantic_mask = np.concatenate(concat_pts_semantic_mask, axis=0)

        return points, pts_semantic_mask

    def transform(self, point_cloud, dataset) -> dict:
        if np.random.rand() > self.prob:
            return point_cloud

        xyz = point_cloud['point_cloud']
        label = point_cloud['sem_label']

        # get index of other point cloud
        index = np.random.randint(0, len(dataset))

        point_cloud2 = dataset[index]
        xyz2 = point_cloud2['point_cloud']
        label2 = point_cloud2['sem_label']

        xyz1, label1 = self.copy_instance(xyz, label, xyz2, label2)

        point_cloud['point_cloud'] = xyz1
        point_cloud['sem_label'] = label1

        return point_cloud

class InstanceCopyWithRange(object):

    def __init__(self,
                 instance_classes = [1, 2, 3, 4, 5, 6, 7, 8, 18, 19],
                 p: float = 1.0) -> None:
        self.instance_classes = instance_classes
        self.prob = p

    def copy_instance(self, xyz1, label1, xyz2, label2) -> dict:
        points = xyz1
        pts_semantic_mask = label1

        mix_points = xyz2
        mix_pts_semantic_mask = label2

        rand = random.uniform(0, 1)
        if rand > 0.5:
            mix_points = flipXY(mix_points)
        rand = random.uniform(0, 1)
        if rand > 0.5:
            rot_roll = 0
            rot_pitch = 0
            rot_yaw = 90 #random.uniform(
                #-180, 180)
            mix_points = rotation(mix_points, rot_roll, rot_pitch, rot_yaw)
        rand = random.uniform(0, 1)
        if rand > 0.5:
            mix_points = scale_cloud(mix_points, 0.9, 1.1)

        present_classes = np.unique(mix_pts_semantic_mask)
        candidate_instances = np.intersect1d(self.instance_classes, present_classes)

        selected_instances = candidate_instances
        min_num_points = min(points.shape[0], mix_points.shape[0])
        added_instance = []
        for instance_class in selected_instances:
            mix_mask = mix_pts_semantic_mask == instance_class
            msk_num = mix_mask.sum()
            if msk_num > 0:
                mix_id = np.where(mix_mask)[0]
                mix_id_num_points = mix_id < min_num_points
                mix_id = mix_id[mix_id_num_points]
                points[mix_id] = mix_points[mix_id]
                pts_semantic_mask[mix_id] = mix_pts_semantic_mask[mix_id]
                
                # mix_idx = mix_pts_semantic_mask == instance_class
                # concat_points.append(mix_points[mix_idx])
                # concat_pts_semantic_mask.append(mix_pts_semantic_mask[mix_idx])
                
                
                added_instance.append(instance_class)
        # points = np.concatenate(concat_points, axis=0)
        # pts_semantic_mask = np.concatenate(concat_pts_semantic_mask, axis=0)

        return points, pts_semantic_mask, added_instance, mix_points, mix_pts_semantic_mask

    def transform(self, point_cloud, current_index, dataset) -> dict:
        if np.random.rand() > self.prob:
            return point_cloud, deepcopy(point_cloud)

        xyz = point_cloud['point_cloud']
        label = point_cloud['sem_label']

        # get index of other point cloud
        valid_indices = np.delete(np.arange(len(dataset)), current_index)
        index = np.random.choice(valid_indices)

        point_cloud2 = dataset[index]
        xyz2 = point_cloud2['point_cloud']
        label2 = point_cloud2['sem_label']

        augmented_point_cloud = deepcopy(point_cloud)

        xyz1, label1, add_mask, mix_points, mix_pts_semantic_mask = self.copy_instance(xyz, label, xyz2, label2)

        point_cloud['point_cloud'] = augmented_point_cloud['point_cloud']
        point_cloud['sem_label'] = augmented_point_cloud['sem_label']
        augmented_point_cloud['point_cloud'] = xyz1
        augmented_point_cloud['sem_label'] = label1
        augmented_point_cloud['add_inst'] = add_mask
        augmented_point_cloud['mix_points'] = mix_points
        augmented_point_cloud['mix_sem_label'] = mix_pts_semantic_mask

        return point_cloud, augmented_point_cloud

class RangeMix(object):

    def __init__(self,
                 p: float = 1.0) -> None:
        self.prob = p

    def mix_rows(self, xyz1, label1, xyz2, label2) -> dict:

        # azimuth_rad = - np.arctan2(points[:, 1], - points[:, 0])

        k_mix_inc = np.random.randint(2, 3)

        points = xyz1
        pts_semantic_mask = label1

        points2 = xyz2
        pts_semantic_mask2 = label2

        inclination = np.arctan(points[:, 2] / np.sqrt((points[:, 0]**2) + (points[:, 1]**2)))
        inclination2 = np.arctan(points2[:, 2] / np.sqrt((points2[:, 0]**2) + (points2[:, 1]**2)))
        min_inc = min(inclination.min(), inclination2.min())
        inc_range = (max(inclination.max(), inclination2.max()) - min_inc) / k_mix_inc

        mixed_points = []
        mixed_pts_semantic_mask = []
        for i in range(k_mix_inc):
            if i % 2 == 0:
                mask = ((i * inc_range + min_inc) < inclination) & (inclination < ((i + 1) * inc_range + min_inc))
                mixed_points.append(points[mask])
                mixed_pts_semantic_mask.append(pts_semantic_mask[mask])
            else:
                mask = ((i * inc_range + min_inc) < inclination2) & (inclination2 < ((i + 1) * inc_range + min_inc))
                mixed_points.append(points2[mask])
                mixed_pts_semantic_mask.append(pts_semantic_mask2[mask])

        mixed_points = np.concatenate(mixed_points, axis=0)
        mixed_pts_semantic_mask = np.concatenate(mixed_pts_semantic_mask, axis=0)

        return mixed_points, mixed_pts_semantic_mask

    def transform(self, point_cloud, dataset) -> dict:
        if np.random.rand() > self.prob:
            return point_cloud

        xyz = point_cloud['point_cloud']
        label = point_cloud['sem_label']

        # get index of other point cloud
        index = np.random.randint(0, len(dataset))

        point_cloud2 = dataset[index]
        xyz2 = point_cloud2['point_cloud']
        label2 = point_cloud2['sem_label']

        xyz1, label1 = self.mix_rows(xyz, label, xyz2, label2)

        point_cloud['point_cloud'] = xyz1
        point_cloud['sem_label'] = label1

        return point_cloud

def elastic(x, gran, mag):
    blur0 = np.ones((3, 1, 1)).astype('float32') / 3
    blur1 = np.ones((1, 3, 1)).astype('float32') / 3
    blur2 = np.ones((1, 1, 3)).astype('float32') / 3
    bb = (np.abs(x).max(0)//gran + 3).astype(np.int32)
    noise = [np.random.randn(bb[0], bb[1], bb[2]).astype('float32') for _ in range(3)]
    noise = [scipy.ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
    noise = [scipy.ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
    noise = [scipy.ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
    noise = [scipy.ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
    noise = [scipy.ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
    noise = [scipy.ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
    ax = [np.linspace(-(b-1)*gran, (b-1)*gran, b) for b in bb]
    interp = [scipy.interpolate.RegularGridInterpolator(ax, n, bounds_error=0, fill_value=0) for n in noise]
    def g(x_):
        return np.hstack([i(x_)[:,None] for i in interp])
    return x + g(x) * mag

class RangeAugmentParams(object):
    '''
    Adapted from Z. Zhuang et al. https://github.com/ICEORY/PMF
    '''

    def __init__(self, p_hflip=0., p_rscale=0.0, rscale_min=0.5, rscale_max=2.0, p_jitter=0.0):

        self.p_hflip = p_hflip
        self.p_rscale = p_rscale
        self.p_rscale_min = rscale_min
        self.p_rscale_max = rscale_max
        self.p_jitter = 0.0

    def sefScaleParams(self, p_rscale, rscale_min, rscale_max):
        self.p_rscale = p_rscale
        self.rscale_min = rscale_min
        self.rscale_max = rscale_max

    def setFlipProb(self, p_hflip):
        self.p_hflip = p_hflip

    def setJitterProb(self, p_jitter):
        self.p_jitter = p_jitter

    def __str__(self):
        print('=== Augmentor parameters ===')
        print('p_hflip: {}'.format(self.p_hflip))
        print('p_rscale: {}, rscale_min: {}, rscale_max: {}'.format(
            self.p_rscale, self.rscale_min, self.rscale_max))
        print('p_jitter: {}'.format(self.p_jitter))

class RangeAugmentor(object):
    def __init__(self, params: AugmentParams):
        self.parmas = params

    @staticmethod
    def jitter(proj_tensor, jitter_std=0.01, clip=0.03):
        C, H, W = proj_tensor[:-2].shape
        jittered_data = np.clip(jitter_std * np.random.randn(C - 1, H, W), -1*clip, clip)  
        max_range, min_range = torch.max(proj_tensor[:-2][:1]), torch.min(proj_tensor[:-2][:1])
        max_z, min_z = torch.max(proj_tensor[:-2][1:2]), torch.min(proj_tensor[:-2][1:2])
              
        proj_tensor[:-2][:2] = proj_tensor[:-2][:2] + jittered_data
        return proj_tensor

    @staticmethod
    def hflip(proj_tensor, px, py, points_xyz, sem_label):
        # flip the tensor horizontally
        proj_tensor = torch.flip(proj_tensor, [2])
        img_width = proj_tensor.shape[2]
        px = img_width - px - 1
        return proj_tensor, px, py, points_xyz, sem_label

    @staticmethod
    def scale_rv(proj_tensor, px, py, points_xyz, sem_label, rscale_min, rscale_max):
        feat_tensor = proj_tensor[:-2]
        sem_tensor = proj_tensor[-2:-1]
        mask_tensor = proj_tensor[-1:]
        original_size = feat_tensor.shape[1:]
        scale_x = np.random.uniform(rscale_min, rscale_max)
        scale_y = np.random.uniform(rscale_min, rscale_max)
        new_w = int(original_size[1] * scale_x)
        new_h = np.maximum(int(original_size[0] * scale_y), original_size[0])
        if new_h == original_size[0]:
            scale_y = 1
        feat_tensor = torch.nn.functional.interpolate(feat_tensor.unsqueeze(0), size=(new_h, new_w), mode='bilinear')
        sem_tensor = torch.nn.functional.interpolate(sem_tensor.unsqueeze(0), size=(new_h, new_w), mode='nearest')
        mask_tensor = torch.nn.functional.interpolate(mask_tensor.unsqueeze(0), size=(new_h, new_w), mode='nearest')
        proj_tensor = torch.cat([feat_tensor, sem_tensor, mask_tensor], dim=1).squeeze(0)
        px = px * scale_x
        py = py * scale_y
        hist = {
            'scale_x': scale_x,
            'scale_y': scale_y,
            'new_w': new_w,
            'new_h': new_h
        }
        return proj_tensor, px, py, points_xyz, sem_label, hist

    def doAugmentation(self, proj_tensor, px, py, points_xyz, sem_label):
        # flip augment
        aug_history = {}
        aug_history['hflip'] = False
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_hflip:
            proj_tensor, px, py, points_xyz, sem_label = self.hflip(proj_tensor, px, py, points_xyz, sem_label)
            aug_history['hflip'] = True

        # scale augment
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_rscale:
            proj_tensor, px, py, points_xyz, sem_label, hist = self.scale_rv(proj_tensor, px, py, points_xyz, sem_label, self.parmas.rscale_min, self.parmas.rscale_max)
            aug_history['rscale'] = hist
            
        rand = random.uniform(0, 1)
        if rand < self.parmas.p_jitter:
            proj_tensor = self.jitter(proj_tensor)
            aug_history['jitter'] = True    
            
        return proj_tensor, px, py, points_xyz, sem_label, aug_history
    
    
