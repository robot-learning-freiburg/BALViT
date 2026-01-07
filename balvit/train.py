# Copyright 2023 - Valeo Comfort and Driving Assistance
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


import datetime
import os
import pickle
import random
import time
from functools import partial
from pathlib import Path

import dataset
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import utils
import utils.tools as tools
import wandb
import yaml
from option import Option
from torchvision.utils import save_image
from utils.inference.inference_utils import inference
from utils.metrics.eval_results import eval_results

DATASET_CONFIG_ROOT_PATH = Path(__file__).parent / "dataset"


class Trainer(object):
    def __init__(self, settings: Option, model: nn.Module, recorder=None):
        # Init params
        self.settings = settings
        self.recorder = recorder
        self.model = model.cuda()
        self.remain_time = tools.RemainTime(self.settings.n_epochs)

        # Init data loader
        self.data_config = None
        self.train_loader, self.val_loader, self.test_loader, \
            self.train_sampler, self.val_sampler, self.test_sampler = self._initDataloader()

        # Init criterion
        self.criterion = self._initCriterion()

        # Init optimizer
        self.optimizer = self._initOptimizer()

        if tools.is_dist_avail_and_initialized():
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model).cuda()
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.settings.gpu],
                find_unused_parameters=True)

        # Get metrics
        self.metrics = utils.metrics.IOUEval(
            n_classes=self.settings.n_classes, device=torch.device('cpu'),
            ignore=self.ignore_class, is_distributed=self.settings.distributed)
        self.metrics.reset()

        # Define scheduler
        self.scheduler = utils.optim.WarmupCosineLR(
            optimizer=self.optimizer,
            lr=self.settings.lr,
            warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
            momentum=0.9,
            max_steps=len(self.train_loader) * (
                        self.settings.n_epochs - self.settings.kd_warmup - self.settings.warmup_epochs))
        
        if self.settings.stepwise_lr:
            self.scheduler = utils.optim.WarmupStepLR(
            optimizer=self.optimizer,
            lr=self.settings.lr,
            warmup_steps=self.settings.warmup_epochs * len(self.train_loader),
            momentum=0.9,
            step=200 * len(self.train_loader))

        if self.settings.kd_warmup > 0:
            kd_warmup_warmup = int(self.settings.kd_warmup * 0.1)
            self.warmup_scheduler = utils.optim.WarmupCosineLR(
                optimizer=self.optimizer,
                lr=self.settings.lr,
                warmup_steps=kd_warmup_warmup * len(self.train_loader),
                momentum=0.9,
                max_steps=len(self.train_loader) * (self.settings.kd_warmup - kd_warmup_warmup))
            
        if self.settings.use_knn:
            knn_params = {
            'knn': settings.knn_k,
            'search': settings.knn_search,
            'sigma': settings.knn_sigma,
            'cutoff': settings.knn_cutoff,
        }

        # For mixed precision training
        self.fp16_scaler = None
        if self.settings.use_fp16:
            self.fp16_scaler = torch.cuda.amp.GradScaler()

    def _initOptimizer(self):
        params = self.model.parameters()
        adamw_optimizer = torch.optim.AdamW(params=filter(lambda p: p.requires_grad, params),
                                            lr=self.settings.lr,
                                            weight_decay=0.01)
        return adamw_optimizer

    def _initDataloader(self, epoch=0):
        # NuScenes dataset
        if self.settings.dataset == 'nuScenes':
            print('----Using nuScenes dataset----')
            version = 'v1.0-mini' if self.settings.use_mini_version else 'v1.0-train-val-test'
            assert self.settings.use_trainval is False

            trainset = dataset.nuScenes.Nuscenes(
                dataroot=self.settings.data_root, version=version, split='train')
            valset = dataset.nuScenes.Nuscenes(
                dataroot=self.settings.data_root, version=version, split='val')
            testset = dataset.nuScenes.Nuscenes(
                dataroot=self.settings.data_root, version=version, split='test')

            self.mapped_cls_name = trainset.mapped_cls_name
            self.ignore_class = [0]
            self.cls_weight = np.ones(self.settings.n_classes)
            self.cls_weight[0] = 0

            self.data_split = 'test' if self.settings.test_only else 'val'
            self.data_config = {
                "color_map": dataset.nuScenes.COLOR_MAP,
                "labels": trainset.mapped_cls_name,
            }

        # SemanticKitti dataset
        elif self.settings.dataset == 'SemanticKitti':
            data_config_path = str(DATASET_CONFIG_ROOT_PATH / "semantic_kitti/semantic-kitti.yaml")
            self.data_config = yaml.safe_load(open(data_config_path, 'r'))

            if self.settings.use_mini_version:
                train_sequences = [0]
            elif self.settings.use_trainval:
                train_sequences = self.data_config['split']['train'] + self.data_config['split']['valid']
            else:
                train_sequences = self.data_config['split']['train']

            # Prerequisite: we always have [train, val, test] set

            trainset = dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=train_sequences,
                config_path=data_config_path, 
                split='train', skip_ratio=self.settings.dataset_skip_step_org)

            valset = dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=self.data_config['split']['valid'],
                config_path=data_config_path,
                has_label=True, split='val',
            )

            testset = dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=self.data_config['split']['test'],
                config_path=data_config_path, split='test',
                has_label=True,
            )

            self.cls_weight = 1 / (trainset.cls_freq + 1e-3)
            self.ignore_class = []
            for cl, _ in enumerate(self.cls_weight):
                if trainset.data_config['learning_ignore'][cl]:
                    self.cls_weight[cl] = 0
                if self.cls_weight[cl] < 1e-10:
                    self.ignore_class.append(cl)
            if self.recorder is not None:
                self.recorder.logger.info('weight: {}'.format(self.cls_weight))
            self.mapped_cls_name = trainset.mapped_cls_name

        else:
            raise ValueError(
                'invalid dataset: {}'.format(self.settings.dataset)
            )

        print(f"Total number of samples: {len(trainset)}")

        train_point_cloud_dataset = dataset.PointCloudDataset(
            dataset=trainset,
            config=self.settings.config,
            do_augment=True, 
            use_kpconv=False, 
            data_len=self.settings.limit_train_samples if self.settings.limit_train_samples else -1,
            dataset_skip_step=self.settings.dataset_skip_step,
            repeat_factor=self.settings.repeat_factor,
        )

        val_point_cloud_dataset = dataset.PointCloudDataset(
            dataset=valset,
            config=self.settings.config,
            do_augment=False,
            use_kpconv=False,
            data_len=self.settings.limit_val_samples if self.settings.limit_val_samples else -1,
        )

        test_point_cloud_dataset = dataset.PointCloudDataset(
            dataset=testset,
            config=self.settings.config,
            do_augment=False,
            use_kpconv=False,
            data_len=self.settings.limit_val_samples if self.settings.limit_val_samples else -1,
        )

        dataset_args = {
            "config": self.settings.config,
            "return_uproj": False,
            "do_rv_augment": self.settings.do_rv_augment,
            "align_with_rv": self.settings.align_with_rv,
            "class_aware_crop": self.settings.class_aware_crop,
            "random_mask_rv": self.settings.pretrain
        }
        if self.settings.use_bev_adapter:
            # Select dataset wrapper based on dataset type
            if self.settings.dataset == 'nuScenes':
                dataset_type = dataset.NuScenesDataset
            elif self.settings.dataset == 'SemanticKitti':
                dataset_type = dataset.SemanticKittiDataset
            else:
                raise ValueError(f'Unsupported dataset for BEV adapter: {self.settings.dataset}')
            # TODO max_volume_space=[50,np.pi,3], min_volume_space=[0,-np.pi,-5] for nuscenes
            dataset_args["polar_grid_size"] = self.settings.polar_grid_size
        else:
            dataset_type = dataset.RangeViewDataset

        self.train_dataset = dataset_type(
            point_cloud_dataset=train_point_cloud_dataset,
            is_train=True, 
            **dataset_args
        )
        dataset_args["return_uproj"] = True
        dataset_args["do_rv_augment"] = False
        dataset_args["class_aware_crop"] = False
        self.val_dataset = dataset_type(
            point_cloud_dataset=val_point_cloud_dataset,
            is_train=False,
            **dataset_args
        )

        self.test_dataset = dataset_type(
            point_cloud_dataset=test_point_cloud_dataset,
            is_train=False,
            **dataset_args
        )

        collate_fn = dataset.custom_collate_kpconv_fn # if self.settings.use_kpconv else None
        init_fn = partial(_init_fn, epoch=epoch, seed=self.settings.seed)

        collate_fn = dataset.rv_bev_collate_kpconv_fn

        train_sampler, val_sampler, test_sampler = None, None, None
        if tools.is_dist_avail_and_initialized():
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_dataset)
            val_sampler = torch.utils.data.distributed.DistributedSampler(self.val_dataset, shuffle=False)
            test_sampler = torch.utils.data.distributed.DistributedSampler(self.test_dataset, shuffle=False)

        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.settings.batch_size,
            num_workers=self.settings.num_workers,
            shuffle=True if train_sampler is None else False,
            sampler=train_sampler,
            drop_last=True,
            collate_fn=collate_fn,
            worker_init_fn=init_fn)

        val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.settings.batch_size_val,
            num_workers=self.settings.num_workers,
            drop_last=False,
            sampler=val_sampler,
            collate_fn=collate_fn,
            worker_init_fn=init_fn)

        test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.settings.batch_size_val,
            num_workers=self.settings.num_workers,
            drop_last=False,
            sampler=test_sampler,
            collate_fn=collate_fn,
            worker_init_fn=init_fn)

        return train_loader, val_loader, test_loader, train_sampler, val_sampler, test_sampler

    def _initCriterion(self):
        criterion = {}
        criterion['lovasz'] = utils.optim.Lovasz_softmax(ignore=0)

        if self.settings.dataset == 'SemanticKitti':
            alpha = np.log(1 + self.cls_weight)
            alpha = alpha / alpha.max()
        elif self.settings.dataset == 'nuScenes':
            alpha = np.ones(self.settings.n_classes)
        alpha[0] = 0
        if self.recorder is not None:
            self.recorder.logger.info('focal_loss alpha: {}'.format(alpha))

            criterion['focal_loss'] = utils.optim.FocalSoftmaxLoss(
                self.settings.n_classes, gamma=2, alpha=alpha, softmax=False)


        self.aux_loss_weights = self.settings.aux_loss_weights
        # Set device
        for _, v in criterion.items():
            v.cuda()
        return criterion

    def compute_losses(self, output_softmax, label, mask, patch_embed, epoch=100, output2d=None, label2d=None, polarlabel2d=None):
        if epoch >= self.settings.kd_warmup and output_softmax is not None:
            loss_lovasz = self.criterion['lovasz'](output_softmax, label)
            loss_focal = self.criterion['focal_loss'](output_softmax, label, mask=mask)
            loss_dict = {"focal_loss": loss_focal, "lovasz": loss_lovasz}
            total_loss = loss_focal + loss_lovasz
            if output2d is not None and len(output2d[0].shape) == 5:
                output2d_softmax = F.softmax(output2d[0], dim=1)
                output_shape = output2d_softmax.shape  # (B, C, H, W, D)

                # Ensure proper permutation and reshaping for Lovasz loss
                output2d_reshaped = output2d_softmax.permute(0, 4, 1, 2, 3).contiguous()  # (B, D, C, H, W)
                output2d_reshaped = output2d_reshaped.view(output_shape[0] * output_shape[-1], 
                                                        output_shape[1], output_shape[2], output_shape[3])  # (B*D, C, H, W)

                polarlabel2d_reshaped = polarlabel2d.permute(0, 3, 1, 2, ).contiguous()  # Match (B, D, H, W)
                polarlabel2d_reshaped = polarlabel2d_reshaped.view(-1, output_shape[2], output_shape[3])  # (B*D, H, W)

                aux_loss_lovasz = self.criterion['lovasz'](output2d_reshaped, polarlabel2d_reshaped.long())

                # Ensure proper permutation and reshaping for Focal loss
                output2d_focal = output2d_softmax.permute(0, 2, 3, 4, 1).contiguous()  # (B, H, W, D, C)
                output2d_focal = output2d_focal.view(-1, output_shape[1])  # (B*H*W*D, C)

                label2d_reshaped = label2d.view(-1)  # Flatten to match (B*H*W*D,)
                
                aux_loss_focal = self.criterion['focal_loss'](output2d_focal, label2d_reshaped.long())

                total_loss += (aux_loss_lovasz + aux_loss_focal)
                loss_dict["aux_lovasz"] = aux_loss_lovasz
                loss_dict["aux_focal"] = aux_loss_focal
            
        elif output_softmax is None and not self.settings.use_ce and not self.settings.pretrain:
            label2d_valid = label2d.long()
            valid_mask = label2d_valid != 0
            total_lovasz_loss = 0.0
            total_focal_loss = 0.0
            if polarlabel2d is not None:
                outputpolar2d, output2d = output2d[0:3], output2d[3:]
                polar_mask = polarlabel2d != 0
                for j in range(len(outputpolar2d)):
                    outputpolar2d_softmax = F.softmax(outputpolar2d[j], dim=1)
                    loss_lovasz = self.criterion['lovasz'](outputpolar2d_softmax, polarlabel2d)
                    loss_focal = self.criterion['focal_loss'](outputpolar2d_softmax, polarlabel2d, mask=polar_mask)
                    total_lovasz_loss += loss_lovasz * (self.aux_loss_weights[j] - 0.2)
                    total_focal_loss += loss_focal * (self.aux_loss_weights[j] - 0.2)

            for j in range(len(output2d)):
                output2d_softmax = F.softmax(output2d[j], dim=1)
                loss_lovasz = self.criterion['lovasz'](output2d_softmax, label2d_valid)
                loss_focal = self.criterion['focal_loss'](output2d_softmax, label2d_valid, mask=valid_mask)
                total_lovasz_loss += loss_lovasz * self.aux_loss_weights[j]
                total_focal_loss += loss_focal * self.aux_loss_weights[j]

            loss_dict = {"focal_loss": total_focal_loss, "lovasz": total_lovasz_loss}
            total_loss = total_lovasz_loss + total_focal_loss
        else:
            # required for logging
            loss_dict = {"focal_loss": torch.tensor(0), "lovasz": torch.tensor(0)}
            total_loss = torch.tensor([0.0]).cuda()



        return total_loss, loss_dict


    def run(self, epoch, mode='Train', print_results=False, save_results_path=None):


        return self.run_with_kpconv(
                epoch=epoch, mode=mode,
                print_results=print_results,
                save_results_path=save_results_path)

    # Method for training and validation when using the KPConv layer
    def run_with_kpconv(self, epoch, mode='Train', print_results=False, save_results_path=None):
        if mode == 'Train':
            dataloader = self.train_loader
            self.model.train()
            if self.settings.blocks_in_eval_mode:
                if tools.is_dist_avail_and_initialized():
                    self.model.module.balvit.encoder.blocks.eval()
                else:
                    self.model.balvit.encoder.blocks.eval()
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
        elif mode == 'Validation':
            dataloader = self.val_loader
            self.model.eval()
        elif mode == 'Test':
            dataloader = self.test_loader
            self.model.eval()
        else:
            raise ValueError('invalid mode: {}'.format(mode))

        track_remain_time_1epoch = tools.RemainTime(1)


        model_without_ddp = self.model
        if hasattr(self.model, 'module'):
            model_without_ddp = self.model.module

        # Init metrics
        loss_meter = tools.AverageMeter()
        self.metrics.reset()

        total_iter = len(dataloader)
        t_start = time.time()

        # Since validation is performed on batch size 1, we use this to group the results.
        # We first collect them as list and stack them at the end.
        val_batch_hist = {
            "dataset": self.settings.dataset,
            "points_xyz": [],
            "labels_3d": [],
            "mask_3d": [],
            "pred_3d": [],
            "color_map": self.data_config["color_map"],
            "labels": self.data_config["labels"],
        }

        for i, batch_dict in enumerate(dataloader):

            # Quick evaluation mode: limit number of samples
            if mode in ['Validation', 'Test'] and hasattr(self.settings, 'limit_test_samples') and self.settings.limit_test_samples:
                if i >= self.settings.limit_test_samples:
                    print(f"Quick eval: Processed {i} samples, stopping...")
                    break

            t_process_start = time.time()

            # 2D inputs
            input_feature = batch_dict['input2d'].cuda(non_blocking=True)

            # 3D inputs
            py = batch_dict['py'].cuda(non_blocking=True)
            px = batch_dict['px'].cuda(non_blocking=True)
            pxyz = batch_dict['points_xyz'].cuda(non_blocking=True)
            knns = batch_dict['knns'].cuda(non_blocking=True)
            labels3d = batch_dict['labels'].cuda(non_blocking=True).unsqueeze(1).unsqueeze(2)
            label2d = batch_dict['label2d'].cuda(non_blocking=True)
            labels3d = labels3d * labels3d.ge(1).long()
            mask_3d = labels3d.ge(1).float()
            num_points = batch_dict['num_points']
            polarlabel2d = None
            model_forward_args = {'im': input_feature, 'px': px, 'py': py, 'pxyz': pxyz, 'pknn': knns, 'num_points': num_points, 'intermediate_features': True}

            if 'polar_xyz' in batch_dict:
                polar_xyz = batch_dict['polar_xyz'].cuda(non_blocking=True)
                polar_grid_ind = batch_dict['polar_grid_ind'].cuda(non_blocking=True)
                no_points = batch_dict['no_points'].cuda(non_blocking=True)
                model_forward_args.update({'polar_xyz': polar_xyz, 'polar_grid_ind': polar_grid_ind, 'no_points': no_points})
                if self.settings.use_bev_adapter:
                    polar_xyz_org = batch_dict['polar_xyz_org'].cuda(non_blocking=True)
                    model_forward_args.update({'polar_xyz_org': polar_xyz_org})

            # Forward propagation
            if mode == 'Train':
                if self.settings.use_bev_adapter:
                    polarlabel2d = batch_dict['polar_sem_label'].cuda(non_blocking=True)
                with torch.amp.autocast(device_type='cuda', enabled=self.fp16_scaler is not None):
                    output3d, output2d, patch_embed = self.model(model_forward_args)
                    
                    if output3d is not None:
                        output3d_softmax = F.softmax(output3d, dim=1)
                    else:
                        output3d_softmax = None
                    
                    total_loss, loss_dict = self.compute_losses(output3d_softmax, labels3d, mask_3d, patch_embed,
                                                                epoch=epoch, label2d=label2d, output2d=output2d, polarlabel2d=polarlabel2d)

                    if not torch.isfinite(total_loss).all():
                        print("Loss is not finite")
                        print("Saving the input and output for debugging")

                        # save the input and output for debugging
                        pickle_file = str(Path(self.settings.save_path) / "infinite_loss_batch.pkl")
                        pickle_dict = {
                            "input": batch_dict,
                            "output": {
                                "output3d": output3d,
                                "output3d_softmax": output3d_softmax,
                                "labels3d": labels3d,
                                "mask_3d": mask_3d
                            }
                        }
                        with open(pickle_file, "wb") as f:
                            pickle.dump(pickle_dict, f)

                        if self.settings.log_to_wandb:
                            artifact = wandb.Artifact("infinite_loss_batch.pkl", type="debug")
                            artifact.add_file(pickle_file)

                def backward():
                    # Backward
                    self.optimizer.zero_grad()
                    if self.fp16_scaler is None:
                        total_loss.backward()
                        self.optimizer.step()
                    else:
                        self.fp16_scaler.scale(total_loss).backward()
                        self.fp16_scaler.step(self.optimizer)
                        self.fp16_scaler.update()
                    torch.cuda.empty_cache()
                try:
                    backward()

                except RuntimeError as e:
                    print(f"RuntimeError: {e}")
                    print("Saving the input and output for debugging")

                    # Save input, prediction, labels, and losses
                    debug_dump = {
                        "input": batch_dict,
                        "output": {
                            "output3d": output3d.cpu(),
                            "output3d_softmax": output3d_softmax.cpu(),
                            "labels3d": labels3d.cpu(),
                            "mask_3d": mask_3d.cpu()
                        },
                        "loss": {
                            "total_loss": total_loss.cpu(),
                            "loss_lovasz": loss_dict["lovasz"].cpu(),
                            "loss_focal": loss_dict["focal_loss"].cpu(),
                        }
                    }
                    current_rank = tools.get_rank()
                    file_path = Path(self.settings.save_path) / f"debug_batch_rank_{current_rank}.pkl"
                    print(f"Saving debug batch of rank {current_rank} to {file_path}")
                    with open(file_path, "wb") as f:
                        pickle.dump(debug_dump, f)
                        
                    self.optimizer.zero_grad()    
                    torch.cuda.empty_cache()

                # Update lr after backward (required by pytorch)
                if (self.settings.kd_warmup > 0) and (self.settings.kd_warmup > epoch):
                    self.warmup_scheduler.step()
                else:
                    self.scheduler.step()
            else:
                with torch.no_grad():
                    # Validation
                    im_meta = dict(flip=False)
                    with torch.amp.autocast(device_type='cuda', enabled=self.fp16_scaler is not None):
                        output_features2d = inference(
                            model_without_ddp.balvit,
                            model_forward_args,
                            im_meta,
                            ori_shape=input_feature.shape[2:4],
                            window_size=self.settings.window_size,
                            window_stride=self.settings.window_stride,
                            polar_grid_size=self.settings.polar_grid_size,
                            batch_size=input_feature.shape[0],
                            use_knn=self.settings.use_knn,
                            knn_args=None,
                            use_kpconv=True)

                        if not self.settings.use_knn and not self.settings.pretrain:
                            output3d = output_features2d
                            new_output2d = None
                            num_points_start = 0
                            num_points_end = 0
                    if not self.settings.use_knn and not self.settings.pretrain:
                        output3d_softmax = F.softmax(output3d, dim=1)

                        # Loss calculation
                        total_loss, loss_dict = self.compute_losses(output3d_softmax, labels3d, mask_3d, None,
                                                                epoch=epoch, label2d=label2d, output2d=new_output2d)
                    else:
                        # Apply KNN post-processing, loss calcuation is set to 0 for now. 
                        total_loss = torch.tensor([0.0]).cuda()
                        loss_dict = {"focal_loss": torch.tensor(0), "lovasz": torch.tensor(0)}    
                    torch.cuda.empty_cache()    
            # Measure IoU and record loss
            loss = total_loss.mean()
            num_points_start = 0
            num_points_end = 0
            
            if self.settings.use_knn and mode == 'Train':
                with torch.no_grad():
                    if isinstance(output2d, list):
                        argmax2d = output2d[-1].argmax(dim=1)
                    else:
                        argmax2d = output2d.argmax(dim=1)
                    self.metrics.addBatch(argmax2d, label2d.long())  # 2D predictions
            elif not self.settings.pretrain:
                for bs_i in range(input_feature.shape[0]):
                    num_points_end = num_points_end + model_forward_args['num_points'][bs_i]
                    with torch.no_grad():
                        if self.settings.use_knn:
                            argmax3d = output_features2d[num_points_start:num_points_end]
                        else:    
                            output3d_bs_i = output3d[num_points_start:num_points_end]
                            argmax3d = output3d_bs_i.argmax(dim=1)
                    self.metrics.addBatch(argmax3d, labels3d[num_points_start:num_points_end])  # 3D predictions
                    num_points_start = num_points_end
            loss_meter.update(loss.item(), input_feature.size(0))

            # Save the predictions
            if mode != 'Train' and save_results_path is not None:
                pred_np = argmax3d.cpu().numpy()
                pred_np = pred_np.reshape((-1)).astype(np.int32)
                index = batch_dict['index']
                assert index.shape[0] == 1
                index = index.item()
                if self.settings.dataset == 'nuScenes':
                    pred_path = os.path.join(save_results_path, 'lidarseg', self.data_split)
                    nu_dataset = self.val_loader.dataset.dataset

                    if not os.path.isdir(pred_path):
                        os.makedirs(pred_path)
                    pred_result_path = os.path.join(pred_path, '{}_lidarseg.bin'.format(index))
                    pred_np.tofile(pred_result_path)

                elif self.settings.dataset == 'SemanticKitti':
                    sk_dataset = self.val_loader.dataset.dataset
                    pred_np_origin = sk_dataset.class_map_lut_inv[pred_np]
                    seq_id, frame_id = sk_dataset.parsePathInfoByIndex(index)
                    pred_path = os.path.join(save_results_path, 'sequences', seq_id, 'predictions')
                    if not os.path.isdir(pred_path):
                        os.makedirs(pred_path)
                    pred_result_path = os.path.join(pred_path, '{}.label'.format(frame_id))
                    pred_np_origin.tofile(pred_result_path)

                # Save the input and output of batch 0 for visualization
                if self.settings.save_eval_results:
                    val_batch_hist["points_xyz"].append(pxyz[None, ...].cpu().numpy())
                    val_batch_hist["mask_3d"].append(mask_3d[None, ...].cpu().numpy())

                    if self.settings.dataset == 'nuScenes':
                        val_batch_hist["labels_3d"].append(labels3d.cpu().numpy())
                        val_batch_hist["pred_3d"].append(pred_np[None, ...])

                    elif self.settings.dataset == 'SemanticKitti':
                        val_batch_hist["labels_3d"].append(
                            sk_dataset.class_map_lut_inv[labels3d.cpu().numpy()][None, ...]
                        )
                        val_batch_hist["pred_3d"].append(pred_np_origin[None, ...])

            # Timer logger
            t_process_end = time.time()
            data_cost_time = t_process_start - t_start
            process_cost_time = t_process_end - t_process_start
            self.remain_time.update(cost_time=(time.time() - t_start), mode=mode)
            remain_time = datetime.timedelta(
                seconds=self.remain_time.getRemainTime(
                    epoch=epoch, iters=i, total_iter=total_iter, mode=mode))

            track_remain_time_1epoch.update(cost_time=(time.time() - t_start), mode=mode)
            remain_time_1epoch = datetime.timedelta(
                seconds=track_remain_time_1epoch.getRemainTime(
                    epoch=0, iters=i, total_iter=total_iter, mode=mode))

            t_start = time.time()

            # Logging
            if (i % self.settings.log_frequency == 0) or (i == total_iter - 1):
                with torch.no_grad():
                    mean_iou, _, mean_acc, _ = self.metrics.getIoUnAcc()
                if self.recorder is not None:
                    for g in self.optimizer.param_groups:
                        lr = g['lr']
                        break
                    log_str = '>>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] '.format(
                        mode, self.settings.n_epochs -1, epoch, total_iter, i + 1, data_cost_time, process_cost_time)
                    log_str += 'LR {} Loss {:0.4f} Acc {:0.4f} IOU {:0.4F} '.format(
                        lr, loss.item(), mean_acc.item(), mean_iou.item())
                    log_str += 'RT {} '.format(remain_time)
                    log_str += 'RT PER EPOCH {}'.format(remain_time_1epoch)
                    self.recorder.logger.info(log_str)
                if self.settings.log_to_wandb and tools.is_main_process() and  "mse_loss" in loss_dict:
                    wandb_log_dict = {
                        "step": epoch, 
                        f"{mode}_mse": loss_dict["mse_loss"]}
                    wandb.log(wandb_log_dict)
                    
        with torch.no_grad():
            mean_acc, class_acc = self.metrics.getAcc()
            mean_recall, class_recall = self.metrics.getRecall()
            mean_iou, class_iou = self.metrics.getIoU()

            metrics_dict = {
                'mean_acc': mean_acc,
                'class_acc': class_acc,
                'mean_recall': mean_recall,
                'class_recall': class_recall,
                'mean_iou': mean_iou,
                'class_iou': class_iou,
                'conf_matrix': self.metrics.conf_matrix.clone().cpu(),
            }

        loss_dict['loss_meter_avg'] = loss_meter.avg

        # Print results
        if self.recorder is not None:
            # Print validation point-wise results
            if mode == 'Validation' and (print_results or epoch == self.settings.n_epochs - 1):
                eval_results(pixel_or_point='Point',
                             settings=self.settings,
                             recorder=self.recorder,
                             metrics_dict=metrics_dict,
                             dataset=self.val_dataset,
                             print_data_distribution=True)

            elif mode == 'Test':
                eval_results(pixel_or_point='Point',
                             settings=self.settings,
                             recorder=self.recorder,
                             metrics_dict=metrics_dict,
                             dataset=self.val_dataset,
                             print_data_distribution=True)

            # Results at the end of the epoch
            log_str = '>>> {} Loss {:0.4f} Acc {:0.4f} IOU {:0.4F} Recall {:0.4f}'.format(
                mode, loss_meter.avg, mean_acc.item(), mean_iou.item(), mean_recall.item())
            self.recorder.logger.info(log_str)
            self.recorder.logger.info(self.settings.id)

        if self.settings.log_to_wandb and tools.is_main_process():
            wandb_log_dict = {}
            if epoch < self.settings.kd_warmup:
                wandb_log_dict.update({
                    "step": epoch
                })
            else:
                wandb_log_dict.update({
                    f"{mode}_loss": loss_dict["loss_meter_avg"],
                    "step": epoch - max(0, self.settings.kd_warmup)
                })

            if "mse_loss" in loss_dict:
                wandb_log_dict.update({f"{mode}_mse": loss_dict["mse_loss"]})

            if "focal_loss" in loss_dict:
                wandb_log_dict.update({f"{mode}_loss_focal": loss_dict["focal_loss"]})
            
            if "lovasz" in loss_dict:
                wandb_log_dict.update({f"{mode}_lovasz": loss_dict["lovasz"]})
            
            if "ce_loss" in loss_dict:
                wandb_log_dict.update({f"{mode}_ce": loss_dict["ce_loss"]})
                
            if "aux_lovasz" in loss_dict:
                wandb_log_dict.update({f"{mode}_aux_lovasz": loss_dict["aux_lovasz"]})
            
            if "aux_focal" in loss_dict:
                wandb_log_dict.update({f"{mode}_aux_focal": loss_dict["aux_focal"]})

            if mode == "Train":
                wandb_log_dict.update({"lr": lr})

            elif mode == "Validation":
                if epoch < self.settings.kd_warmup:
                    wandb_log_dict.update({
                        f"kd_{mode}_mean_acc": metrics_dict["mean_acc"],
                        f"kd_{mode}_mean_iou": metrics_dict["mean_iou"],
                        f"kd_{mode}_mean_recall": metrics_dict["mean_recall"],
                    })
                else:
                    wandb.log(wandb_log_dict)
                    wandb_log_dict = {
                        f"{mode}_mean_acc": metrics_dict["mean_acc"],
                        f"{mode}_mean_iou": metrics_dict["mean_iou"],
                        f"{mode}_mean_recall": metrics_dict["mean_recall"],
                        "step": epoch - max(0, self.settings.kd_warmup)
                    }

            else:
                wandb_log_dict.update({
                    f"{mode}_mean_acc": metrics_dict["mean_acc"],
                    f"{mode}_mean_iou": metrics_dict["mean_iou"],
                    f"{mode}_mean_recall": metrics_dict["mean_recall"],
                })
            wandb.log(wandb_log_dict)

        result_metrics = {
            'Acc': mean_acc.item(),
            'IOU': mean_iou.item(),
            'Recall': mean_recall.item()
        }

        if self.settings.save_eval_results:
            pickle_file = str(Path(self.settings.save_path) / "batch_data.pkl")
            with open(pickle_file, "wb") as f:
                pickle.dump(val_batch_hist, f)

        return result_metrics


def _init_fn(worker_id, epoch=0, seed=0):
    seed = seed + worker_id + epoch * 100
    seed = seed % (2 ** 32 - 1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
