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
from pathlib import Path

import utils.tools as tools
import yaml

REPO_ROOT = Path(__file__).parent.parent
CONFIG_ROOT = REPO_ROOT / 'config'


class Option(object):
    def __init__(self, config_path, args):
        self.config_path = config_path
        self.config = yaml.safe_load(open(config_path, 'r'))

        # loads included files, does not overwrites main settings! Assumes only one dict depth!
        for inc in self.config.get("includes", []):
            inc_config = yaml.safe_load(open(f"{CONFIG_ROOT}/{inc}"))
            self.merge_no_overwrite(self.config, inc_config)

        # General options
        self.seed = self.config.get('seed', 0)
        self.gpu = None
        self.rank = 0  # rank of distributed thread
        self.world_size = 1
        self.distributed = False
        self.dist_backend = 'nccl'
        self.dist_url = 'env://'
        self.num_workers = self.config.get('num_workers', 4)  # number of threads used for data loading
        self.log_to_wandb = self.config.get('log_to_wandb', False)
        self.wandb_tags = self.config.get('wandb_tags', "").split()
        self.wandb_project = 'prompt-tuning-range-vit-v2'
        
        # Pretraining
        self.pretrain = self.config.get('pretrain', False)

        # Debug config
        self.print_grad_info = self.config.get('print_grad_info', False)
        self.visualize_range_view_input_num = self.config.get('visualize_range_view_input_num', 0)
        self.limit_train_samples = self.config.get('limit_train_samples', None)
        self.limit_val_samples = self.config.get('limit_val_samples', None)
        self.limit_test_samples = self.config.get('limit_test_samples', None)

        # Data config
        self.dataset = self.config['dataset']
        self.n_classes = self.config['n_classes']
        self.data_root = None
        self.has_label = self.config['has_label']
        self.use_mini_version = False
        self.use_trainval = self.config.get('use_trainval', False)
        self.dataset_skip_step = self.config.get('dataset_skip_step', None)
        self.repeat_factor = self.config.get('repeat_factor', 1)
        self.dataset_skip_step_org = self.config.get('dataset_skip_step_org', None)
        assert self.dataset_skip_step is not None or self.dataset_skip_step_org is not None
        self.interpolate_h_to = self.config.get('interpolate_h_to', None)
        self.interpolate_w_to = self.config.get('interpolate_w_to', None)
        self.do_rv_augment = self.config.get('do_rv_augment', False)
        self.align_with_rv = self.config.get('align_with_rv', False)
        self.class_aware_crop = self.config.get('class_aware_crop', False)

        # Train config
        self.val_frequency = self.config.get('val_frequency', 10)
        self.test_only= False
        self.n_epochs = self.config['n_epochs']  # number of total epochs
        self.batch_size = self.config['batch_size']  # mini-batch size
        self.batch_size_val = self.config.get('batch_size_val', 1)  # validation batch size
        self.lr = self.config['lr']
        self.warmup_epochs = self.config.get('warmup_epochs', 10)
        self.log_frequency = 100
        self.train_result_frequency = self.config.get('train_result_frequency', 100)
        self.use_fp16 = self.config.get('use_fp16', False)  # for mixed-precision training
        self.stepwise_lr = self.config.get('stepwise_lr', False) 
        self.save_epochs = self.config.get('save_epochs', self.n_epochs)
        # Model config
        self.vit_backbone = self.config.get('vit_backbone', 'vit_small_patch16_384')
        self.in_channels = self.config.get('in_channels', 5)
        self.patch_size = self.config.get('patch_size', [2, 8])
        self.patch_stride = self.config.get('patch_stride', [2, 8])
        self.image_size = self.config.get('image_size', [32, 384])
        self.window_size = self.config.get('window_size', [32, 384])
        self.window_stride = self.config.get('window_stride', [32, 256])
        self.original_image_size = self.config.get('original_image_size', [32, 2048])

        # To use KNN Post-processing
        # Values are set from 
        # https://github.com/robot-learning-freiburg/EfficientLPS/blob/main/mmdet/models/efficientlps/KNN.py
        self.use_knn = self.config.get('use_knn', False)
        self.knn_k = self.config.get('knn_k', 5)
        self.knn_search = self.config.get('knn_search', 5)
        self.knn_sigma = self.config.get('knn_sigma', 3.0)
        self.knn_cutoff = self.config.get('knn_cutoff', 1.0)

        # Visual prompt-tuning config
        self.num_prompt_token = self.config.get('num_prompt_token', None)
        self.prompt_type = self.config.get('prompt_type', None)
        self.prompt_dropout = self.config.get('prompt_dropout', None)

        # Bias Tuning
        self.use_bias_tuning = self.config.get('use_bias_tuning', False)

        # ViT-Adapter config
        self.use_vit_adapter = self.config.get('use_vit_adapter', False)
        self.feature_aggregation_space = self.config.get('feature_aggregation_space', '')
        self.interaction_indexes = self.config.get('interaction_indexes', [[0, 5], [6, 11], [12, 17], [18, 23]])
        self.include_injectors = self.config.get('include_injectors', [True, True, True, True])
        self.include_extractors = self.config.get('include_extractors', [True, True, True, True])

        # BEV-Adapter config
        self.polar_grid_size = self.config.get('polar_grid_size', None)
        if self.polar_grid_size is None:
            self.polar_grid_size = (480, 360, 32) # (480, 360, 32)
        self.use_normalization_layers = self.config.get('use_normalization_layers', False)
        self.min_max_rv_norm = self.config.get('min_max_rv_norm', False)
        self.use_bev_adapter = self.config.get('use_bev_adapter', False)
        self.spatial_module = self.config.get('spatial_module', 'BEVSPM')
        
        # Only supported for SPM1 in new BEV adapter
        self.spm_stride = self.config.get('spm_stride', ((2, 2), (2,1), (2,1), (1, 1)))
        self.spm_dilation = self.config.get('spm_dilation', (1, 1, 1, 2))
        self.spm_padding = self.config.get('spm_padding', (1, 1, 1, 2))
        self.pretrained_model_bev = self.config.get('pretrained_model_bev', None)
        self.freeze_bev = self.config.get('freeze_bev', False)
        self.aggregate_features = self.config.get('aggregate_features', True)
        self.bev_adapter_mode = self.config.get('bev_adapter_mode', 'defualt')
        self.add_proj_embed = self.config.get('add_proj_embed', False)
        # Only supported for BEV PE adapter
        self.bev_decoder = self.config.get('bev_decoder', 'progressive_light')

        # LoRA config
        self.use_lora = self.config.get('use_lora', False)
        self.lora_r = self.config.get('lora_r', 8)
        self.lora_r_fc = self.config.get('lora_r_fc', 8)
        self.lora_qkv = self.config.get('lora_qkv', [True, False, True])
        self.lora_fc = self.config.get('lora_fc', False)

        # Freeze encoder params
        self.freeze_vit_encoder = self.config.get('freeze_vit_encoder', False)
        self.freeze_pos_emb = self.config.get('freeze_pos_emb', False)
        self.unfreeze_layernorm = self.config.get('unfreeze_layernorm', False)
        self.unfreeze_attn = self.config.get('unfreeze_attn', False)
        self.unfreeze_ffn = self.config.get('unfreeze_ffn', False)
        self.blocks_in_eval_mode = self.config.get('blocks_in_eval_mode', False)

        # Stem
        self.freeze_stem = self.config.get('freeze_stem', False)
        self.conv_stem = self.config.get('conv_stem', None)
        self.stem_base_channels = self.config.get('stem_base_channels', 32)
        self.D_h = self.config.get('D_h', 256)
        self.num_resnet_blocks = self.config.get('num_resnet_blocks', 4)

        # Decoder
        self.decoder = self.config.get('decoder', 'up_conv')
        self.skip_filters = self.config.get('skip_filters', 0)
        self.num_decoder_layers = self.config.get('num_decoder_layers', 4) 
        self.aux_loss_weights = self.config.get('aux_loss_weights', [0.5, 0.7, 1.0])
        self.num_aux_heads = self.config.get('num_aux_heads', 1)
        self.milestones = self.config.get('milestones', [325, 450])

        # 3D refiner
        self.use_kpconv = self.config.get('use_kpconv', True)
        self.use_ce = self.config.get('use_ce', False)

        # Checkpoint model
        self.checkpoint = self.config.get('checkpoint', None)
        self.pretrained_model = self.config.get('pretrained_model', None)
        self.finetune_pretrained_model = self.config.get('finetune_pretrained_model', False)

        self.kd_weight = self.config.get('kd_weight', 0)
        self.kd_type = self.config.get('kd_type', None)
        self.kd_warmup = self.config.get('kd_warmup', -1)
        self.bev_kd = self.config.get('bev_kd', False)
        self.kd_weight_decline = self.config.get('kd_weight_decline', False)

        # Loading pre-trained patch and positional embeddings
        self.reuse_conv_stem = self.config.get('reuse_conv_stem',
                                               False)  # This overrides reuse_pos_emb and reuse_patch_emb
        self.reuse_pos_emb = self.config.get('reuse_pos_emb', False)
        self.reuse_patch_emb = self.config.get('reuse_patch_emb', False)

        # Save results
        if args.save_path == 'output_pretrain_adapter/':
            self.id = f"{args.id if args.id is not None else self.config['id']}"
        else:
            curr_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.id = f"{curr_datetime}_{args.id if args.id is not None else self.config['id']}"
        self.wandb_group_id = args.id if args.id is not None else self.config['id']
        self.save_eval_results = False
        self.quick_eval = self.config.get('quick_eval', False)
        self.n_eval_samples = self.config.get('n_eval_samples', 8)

        self.save_path = args.save_path
        self.save_path = os.path.join(self.save_path, 'log_{}'.format(self.config['id']))

        if self.test_only:
            self.save_path = os.path.join(self.save_path, f'{self.id}_eval')
        else:
            self.save_path = os.path.join(self.save_path, f'{self.id}_train')

        # -----------------------------------------------------
        # Override settings with args
        self._override_settings_with_args(args)
        self.loadfrom = self.config.get('loadfrom', None)
        # -----------------------------------------------------
        # Check options

        # There is no skip connection if no convolutional stem is used or the linear decoder is used.
        # (If no convolutional stem is used, then we use PatchEmbedding istead).
        if self.conv_stem == 'none' or self.decoder == 'linear':
            assert self.skip_filters == 0

        # If there is a skip connection, it's channel dim has to be D_h.
        if self.skip_filters > 0:
            assert self.skip_filters == self.D_h

        # If a convolutional stem is used, patch_size = patch_stride and there is no patch embedding
        # so we can't load pre-trained weights in the patch embeddings.
        if self.conv_stem != 'none':
            assert self.patch_size == self.patch_stride
            assert self.reuse_patch_emb == False

        if (self.use_bias_tuning
                or self.use_vit_adapter
                or self.use_lora):
            assert self.freeze_vit_encoder

        # No patch and positional embeddings are loaded when training from scratch.
        if self.pretrained_model is None:
            self.reuse_patch_emb = False
            self.reuse_pos_emb = False

        # When using the KPConv layer, the decoder has to be up_conv.
        if self.use_kpconv:
            assert self.decoder == 'up_conv' or self.decoder == 'progressive'

        # The following hyperparameters have to be tuples or lists with two elements.
        tuple_list = [self.patch_size, self.patch_stride,
                      self.image_size, self.window_size, self.window_stride,
                      self.original_image_size]
        for i in tuple_list:
            assert isinstance(i, (list, tuple))
            assert len(i) == 2

        # No patch and positional embeddings are loaded when training from scratch.
        is_training_from_scratch = (self.pretrained_model is None
                                    and self.checkpoint is None
                                    and not self.test_only)
        if is_training_from_scratch:
            assert self.reuse_patch_emb == self.reuse_pos_emb == False
        
        if "range_z_intensity" in self.config['sensor'] and self.config['sensor']['range_z_intensity']:
            self.in_channels = 3
            print ("Using range, z and intensity channels, in_channels set to 3")

        assert len(self.interaction_indexes) == len(self.include_injectors)
        assert len(self.interaction_indexes) == len(self.include_extractors)
            
        
    def _override_settings_with_args(self, args):
        self.data_root = args.data_root
        self.use_mini_version = args.mini
        self.test_only = args.test_only
        self.save_eval_results = args.save_eval_results
        self.log_frequency = args.log_frequency

        # TODO add in config file once settled
        if float(args.kd_weight) == -1:
            self.kd_weight = float(args.kd_weight)
            self.kd_type = args.kd_type
            self.kd_warmup = args.kd_warmup
            self.kd_weight_decline = args.kd_weight_decline
        
        if self.kd_warmup > 0:
            self.n_epochs += self.kd_warmup


        if args.seed != 0:  # override seed in config file
            self.seed = args.seed
        self.quick_eval = args.quick_eval

        if args.debug:
            self.log_to_wandb = False
            self.batch_size = 1
            self.num_workers = 0
            self.pretrained_model = None # '/home/hindel/Documents/033_LVFM/src/lvfm/pretrained_models/CLIP_S.pth' # depth_anything_v2_vits.pth' # '/home/hindel/Documents/033_LVFM/src/lvfm/pretrain/dinov2_vits14_pretrain.pth'

        if args.limit_train_samples:
            # override dataset_skip_step
            self.dataset_skip_step = None
            self.limit_train_samples = args.limit_train_samples

        if args.limit_val_samples:
            self.limit_val_samples = args.limit_val_samples

        if args.limit_test_samples:
            self.limit_test_samples = args.limit_test_samples

        if args.pretrained_model:
            self.pretrained_model = args.pretrained_model

        if args.checkpoint:
            self.checkpoint = args.checkpoint

        if self.checkpoint:
            self.pretrained_model = None
            # self.finetune_pretrained_model = False

        if args.test_only and args.window_stride is not None:
            self.window_stride = [self.window_stride[0], args.window_stride]
            print(f'WINDOW STRIDE: {self.window_stride}')

        if args.world_size != 1:
            self.world_size = args.world_size
            self.batch_size = int(self.batch_size / self.world_size)
            self.num_workers = int((self.num_workers + self.world_size - 1) / self.world_size)

        if args.batch_size is not None:
            self.batch_size = args.batch_size

        if args.num_resnet_blocks is not None:
            self.num_resnet_blocks = args.num_resnet_blocks

        if args.n_epochs is not None:
            self.n_epochs = args.n_epochs
            val_frequency = 10 * ((args.n_epochs // 5) // 10)
            self.val_frequency = val_frequency

        if args.interpolate_h_to is not None:
            self.interpolate_h_to = args.interpolate_h_to
        
        self.wandb_entity = args.wandb_entity

        if args.lora_r is not None:
            self.lora_r = args.lora_r

        if args.lora_r_fc is not None:
            self.lora_r_fc = args.lora_r_fc
            
        # if args.val_batch_size is not None:
        #     self.batch_size_val = args.val_batch_size
        self.batch_size_val = 1
    def check_path(self):
        if tools.is_main_process():
            if os.path.exists(self.save_path):
                print('WARNING: Directory exist: {}'.format(self.save_path))

            if not os.path.isdir(self.save_path):
                os.makedirs(self.save_path)

    def merge_no_overwrite(self, base, new):
        for k, v in new.items():
            if k not in base:
                base[k] = v
            else:
                if isinstance(v, dict) and isinstance(base[k], dict):
                    self.merge_no_overwrite(base[k], v)
