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

import argparse
import datetime
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import wandb

sys.path.append(str(Path(__file__).resolve().parent / "balvit")) # merge

import balvit.models as models
import balvit.utils as utils
import balvit.utils.tools as tools
from balvit.models.balvit_internal import BALViTInternalFactory
from balvit.models.model_utils import resize_pos_embed
from balvit.option import Option


def build_balvit_model(settings):
    balvit_internal = BALViTInternalFactory.create_balvit_internal(settings)
    return models.BALViT(
        balvit_internal=balvit_internal,
        backbone=settings.vit_backbone,
        pretrained_path=settings.pretrained_model,
        reuse_pos_emb=settings.reuse_pos_emb,
        reuse_patch_emb=settings.reuse_patch_emb,
        reuse_conv_stem=settings.reuse_conv_stem,
        kd_conv_stem=settings.conv_stem == "KDConvStem",
        pretrained_path_bev=settings.pretrained_model_bev,
    )

class Experiment(object):
    def __init__(self, settings: Option, wandb_project: str="vanilla-hpo"):
        self.settings = settings

        # Init gpu
        tools.init_distributed_mode(self.settings)
        if self.settings.distributed:
            torch.distributed.barrier()
        else:
            self.settings.gpu = 0

        self.settings.check_path()

        # Set random seed
        random.seed(self.settings.seed)
        torch.manual_seed(self.settings.seed)
        torch.cuda.manual_seed(self.settings.seed)
        np.random.seed(self.settings.seed)
        torch.cuda.set_device(self.settings.gpu)
        torch.backends.cudnn.benchmark = False

        # Init checkpoint
        self.recorder = None
        if tools.is_main_process():
            self.recorder = utils.tools.Recorder(self.settings, self.settings.save_path, wandb_project=wandb_project)

        self.prediction_path = os.path.join(self.settings.save_path, 'preds')

        self.epoch_start = 0

        # Init model
        self.model = self._initModel()

        # Init trainer
        from balvit.train import Trainer
        self.trainer = Trainer(self.settings, self.model, self.recorder)

        # Load checkpoint
        self._loadCheckpoint()

    def _initModel(self):
        # Model
        model = build_balvit_model(
            self.settings
        )

        use_vpt = (self.settings.num_prompt_token
                   and self.settings.prompt_type
                   and self.settings.prompt_dropout)

        use_lora = self.settings.use_lora

        if self.settings.freeze_stem:
            for param in model.balvit.encoder.patch_embed.parameters():
                param.requires_grad = False

        if self.settings.freeze_pos_emb:
            model.balvit.encoder.pos_embed.requires_grad = False

        if self.settings.conv_stem == 'KDConvStem':
            # freeze old linear layers
            for param in model.balvit.encoder.patch_embed_frozen.parameters():
                param.requires_grad = False

        # Freezing the ViT encoder weights.
        if self.settings.freeze_vit_encoder:
            print('==> Freeze the ViT encoder (without the pos_embed and stem)')
            for name, param in model.balvit.encoder.blocks.named_parameters():
                if use_vpt and "prompt" in name:
                    param.requires_grad = True
                elif self.settings.use_bias_tuning and "bias" in name:
                    param.requires_grad = True
                elif use_lora and "lora" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            model.balvit.encoder.norm.weight.requires_grad = False
            model.balvit.encoder.norm.bias.requires_grad = False

            # Unfreeze the LayerNorm layers
            if self.settings.unfreeze_layernorm:
                print('==> Unfreeze the LN layers')
                model.balvit.encoder.norm.weight.requires_grad = True
                model.balvit.encoder.norm.bias.requires_grad = True
                for block_id in range(0, len(model.balvit.encoder.blocks)):
                    model.balvit.encoder.blocks[block_id].norm1.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].norm1.bias.requires_grad = True
                    model.balvit.encoder.blocks[block_id].norm2.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].norm2.bias.requires_grad = True

            if self.settings.unfreeze_attn:
                print('==> Unfreeze the ATTN layers: qkv and proj')
                for block_id in range(0, len(model.balvit.encoder.blocks)):
                    model.balvit.encoder.blocks[block_id].attn.qkv.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].attn.qkv.bias.requires_grad = True
                    model.balvit.encoder.blocks[block_id].attn.proj.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].attn.proj.bias.requires_grad = True

            if self.settings.unfreeze_ffn:
                print('==> Unfreeze the FFN layers: mlp.fc1 and mlp.fc2')
                for block_id in range(0, len(model.balvit.encoder.blocks)):
                    model.balvit.encoder.blocks[block_id].mlp.fc1.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].mlp.fc1.bias.requires_grad = True
                    model.balvit.encoder.blocks[block_id].mlp.fc2.weight.requires_grad = True
                    model.balvit.encoder.blocks[block_id].mlp.fc2.bias.requires_grad = True

        if self.settings.freeze_bev:
            print('==> Freeze the BEV encoder (without the pos_embed and stem)')
            for name, param in model.balvit.encoder.bev_pointnet.pointnet.named_parameters():
                param.requires_grad = False

            stats = model.counter_model_parameters()
            if hasattr(model, 'counter_model_parameters'):
                self.recorder.logger.info(f'Number of model parameters:')
                for key, val in stats.items():
                    self.recorder.logger.info(f'==> {key}: {val}')

            if self.settings.print_grad_info:
                # log the status of require_grad of the model parameters
                self.recorder.logger.info(f"Model's require_grad status:")
                for name, param in model.named_parameters():
                    self.recorder.logger.info(f'==> {name}: {param.requires_grad}')

        return model
    
    def _loadCheckpoint(self):
        if self.settings.checkpoint is not None:
            print(f'Resume training from checkpoint {self.settings.checkpoint}')
            if not os.path.isfile(self.settings.checkpoint):
                raise FileNotFoundError('checkpoint file not found: {}'.format(self.settings.checkpoint))

            checkpoint_data = torch.load(self.settings.checkpoint, map_location='cpu')

            if self.settings.finetune_pretrained_model:
                # When fine-tuning a segmentation model previously pre-trained to another dataset then it
                # is necessary to adapt the (a) pos_embeds and (b) to remove the classification head.
                image_size = self.model.balvit.encoder.image_size
                patch_stride = self.model.balvit.encoder.patch_stride
                if (self.model.balvit.encoder.pos_embed.shape != checkpoint_data['model'][
                    'balvit.encoder.pos_embed'].shape):
                    assert self.model.balvit.encoder.pos_embed.shape[2] == \
                           checkpoint_data['model']['balvit.encoder.pos_embed'].shape[2]
                    gs_new_h = int(image_size[0] // patch_stride[0])
                    gs_new_w = int(image_size[1] // patch_stride[1])
                    num_extra_tokens = 1
                    assert (gs_new_h * gs_new_w + num_extra_tokens) == self.model.balvit.encoder.pos_embed.shape[1]
                    old_len = checkpoint_data['model']['balvit.encoder.pos_embed'].shape[
                                  1] - num_extra_tokens  # remove one for the classification token

                    gs_old_w = gs_new_w
                    gs_old_h = old_len // gs_old_w
                    checkpoint_data['model']['balvit.encoder.pos_embed'] = (
                        resize_pos_embed(checkpoint_data['model']['balvit.encoder.pos_embed'],
                                         grid_old_shape=(gs_old_h, gs_old_w),
                                         grid_new_shape=(gs_new_h, gs_new_w),
                                         num_extra_tokens=num_extra_tokens))
                assert self.model.balvit.encoder.pos_embed.shape == checkpoint_data['model'][
                    'balvit.encoder.pos_embed'].shape
                


                for key in ('balvit.kpclassifier.head.weight', 'balvit.kpclassifier.head.bias'):
                    if key in checkpoint_data['model']:
                        del checkpoint_data['model'][key]

                for key in list(checkpoint_data['model'].keys()):  # Use list() to avoid runtime errors
                    if 'balvit.head.' in key:
                        del checkpoint_data['model'][key]

            checkpoint_data_model = checkpoint_data['model']
            msg = self.model.load_state_dict(checkpoint_data_model,
                                             strict=(not self.settings.finetune_pretrained_model))

            if not self.settings.finetune_pretrained_model:
                if self.settings.test_only is False:
                    self.trainer.optimizer.load_state_dict(checkpoint_data['optimizer'])

                self.epoch_start = checkpoint_data['epoch'] + 1 if 'epoch' in checkpoint_data else 0

                if ('fp16_scaler' in checkpoint_data) and (checkpoint_data['fp16_scaler'] is not None):
                    self.trainer.fp16_scaler.load_state_dict(checkpoint_data['fp16_scaler'])
                
                if self.settings.test_only is False:
                    self.trainer.optimizer.load_state_dict(checkpoint_data['optimizer'])
                    self.trainer.scheduler.finished = True
                    self.trainer.scheduler.cosine_scheduler.load_state_dict(checkpoint_data['scheduler']['cosine_scheduler'].state_dict())
            
        elif self.settings.loadfrom is not None:
            model_path = self.settings.loadfrom
            print(f'==> Loading model from {model_path}')
            model_data = torch.load(model_path, map_location='cpu', weights_only=False)
            self.model.load_state_dict(model_data['model'], strict=False)

    def run(self):
        t_start = time.time()
        if self.settings.test_only:
            save_results_path = self.prediction_path if self.settings.save_eval_results else None

            self.trainer.run(self.epoch_start,
                            mode='Test',
                            print_results=True,
                            save_results_path=save_results_path)

            cost_time = time.time() - t_start
            if self.recorder is not None:
                self.recorder.logger.info('==== Total cost time: {}'.format(
                    datetime.timedelta(seconds=cost_time)))
            return
        
        best_val_result = None



        if self.settings.visualize_range_view_input_num > 0 and tools.is_main_process():
            print("Visualizing range view input")
            self.trainer.visualize_range_view_input(self.settings.visualize_range_view_input_num)

        for epoch in range(self.epoch_start, self.settings.n_epochs):

            # Run one epoch
            self.trainer.run(epoch, mode='Train')
            if settings.class_aware_crop:
                self.trainer.train_dataset.set_epoch(epoch)
            val_result = None
            # Run validation
            if ((epoch + 1) % self.settings.val_frequency == 0) or (epoch == self.settings.n_epochs - 1):
                # or epoch == self.epoch_start):

                if ((epoch + 1) % self.settings.val_frequency == 0) or (epoch == self.settings.n_epochs - 1):
                    val_result = self.trainer.run(epoch, mode='Validation')

                # Save the best result
                if self.recorder is not None and val_result is not None: 
                    self.recorder.logger.info(f'---- Best result after Epoch {epoch} ----')
                    if best_val_result is None:
                        best_val_result = val_result
                    for k, v in val_result.items():
                        if v >= best_val_result[k]:
                            self.recorder.logger.info(
                                'Get better {} model: {}'.format(k, v))
                            saved_path = os.path.join(
                                self.recorder.checkpoint_path, 'best_{}_model.pth'.format(k))
                            saved_path_start = os.path.join(
                                self.recorder.checkpoint_path,
                                'best_{}_model_from_start_{}.pth'.format(k, self.epoch_start))
                            best_val_result[k] = v

                            checkpoint_data = {
                                'model': self.model.state_dict(),
                                'optimizer': self.trainer.optimizer.state_dict(),
                                'epoch': epoch,
                                k: v,
                            }

                            if self.trainer.fp16_scaler is not None:
                                checkpoint_data['fp16_scaler'] = self.trainer.fp16_scaler.state_dict()

                            torch.save(checkpoint_data, saved_path)
                            if self.epoch_start > 0:
                                torch.save(checkpoint_data, saved_path_start)

            # Save checkpoint
            if self.recorder is not None:
                saved_path = os.path.join(self.recorder.checkpoint_path, f'checkpoint.pth')

                state = self.trainer.scheduler.state_dict()
                state["initial_scheduler"] = self.trainer.scheduler.initial_scheduler.state_dict()
                checkpoint_data = {
                    'model': self.model.state_dict(),
                    'optimizer': self.trainer.optimizer.state_dict(),
                    'scheduler': state,
                    'epoch': epoch,
                }
                if self.trainer.fp16_scaler is not None:
                    checkpoint_data['fp16_scaler'] = self.trainer.fp16_scaler.state_dict()
                torch.save(checkpoint_data, saved_path)

                # Logging best results
                if best_val_result is not None:
                    log_str = '>>> Best Result: '
                    for k, v in best_val_result.items():
                        log_str += '{}: {} '.format(k, v)
                    log_str += '\n'
                    self.recorder.logger.info(log_str)


        self.trainer.run(self.settings.n_epochs - 1, mode='Test')

        # Print total cost time
        cost_time = time.time() - t_start
        if self.recorder is not None:
            self.recorder.logger.info('=== Total cost time: {}'.format(
                datetime.timedelta(seconds=cost_time)))

        if tools.is_main_process() and self.settings.log_to_wandb:
            wandb.finish()


def get_parser():
    parser = argparse.ArgumentParser(description='Experiment Options')
    parser.add_argument('config_path', type=str, metavar='config_path',
                        help='path of config file, type: string')
    parser.add_argument('--data_root', type=str, default='datasets/semantic-kitti/sequences',
                        help='path to the data, type: string')
    parser.add_argument('--save_path', type=str, default='outputs',
                        help='path to save the file, type: string')
    parser.add_argument('--id', type=str,
                        help='name to identify the run')
    parser.add_argument('--wandb_project', type=str, default='vanilla-hpo')
    parser.add_argument('--wandb_entity', type=str, default='lidar-peft')
    parser.add_argument('--world_size', type=int, default=1,
                        help='number of gpus, type: int')
    parser.add_argument('--checkpoint', type=str,
                        help='path of checkpoint model for resuming training or evaluation, type: string')
    parser.add_argument('--pretrained_model', type=str,
                        help='path to pre-trained model, type: string')
    parser.add_argument('--window_stride', type=int,
                        help='sliding window stride during validation, type: int')
    parser.add_argument('--mini', action='store_true', help='use mini version of the dataset, type: bool')
    parser.add_argument('--limit_train_samples', type=int, default=None, help='limit the number of training samples')
    parser.add_argument('--limit_val_samples', type=int, default=None, help='limit the number of validation samples')
    parser.add_argument('--limit_test_samples', type=int, default=None, help='limit the number of test samples')
    parser.add_argument('--test_only', action='store_true', help='run inference on the test split')
    parser.add_argument('--save_eval_results', action='store_true', help='save the predictions')
    parser.add_argument('--log_frequency', type=int, default=100, help='logging frequency')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--debug', action='store_true', help='debug model')
    parser.add_argument('--quick_eval', action='store_true', help='evaluate only a few samples')

    # KD settings
    parser.add_argument('--kd_weight', type=float, default=1.0, help='kd weight')
    parser.add_argument('--kd_type', choices=['hist', 'simple', 'cka', 'cka_uc', 'kd_l'], default=None,
                        help='which loss function to use.')
    parser.add_argument('--kd_warmup', type=int, default=-1, help='warm-up period for kd.')
    parser.add_argument('--kd_weight_decline', action='store_true', help='reduce weight of kd during training.')


    # HPO overrides
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--val_batch_size', type=int, default=None)
    parser.add_argument('--num_resnet_blocks', type=int, default=None)
    parser.add_argument('--n_epochs', type=int, default=None)
    parser.add_argument('--interpolate_h_to', type=int, default=None)

    # lora params
    parser.add_argument('--lora_r', type=int, default=None)
    parser.add_argument('--lora_r_fc', type=int, default=None)
    return parser


if __name__ == '__main__':
    import os
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1" 
    parser = get_parser()
    args = parser.parse_args()
    if args.world_size == 1:
        args.world_size = torch.cuda.device_count()
        print("World size", args.world_size)
    settings = Option(args.config_path, args)
    exp = Experiment(settings, wandb_project=args.wandb_project)

    try:
        exp.run()
    except Exception as e:
        print("Experiment raised error")
        print(e)
        if settings.distributed:
            torch.distributed.destroy_process_group()
        raise e

    print("Done")
