import torch
import torch.nn.functional as F
from torch import nn

from .balvit_kpconv import BALViT_KPConv, KPClassifier, RangeBevViT
from .bev import BEVAdapter
from .decoders import (DecoderLinear, DecoderProgressive,
                       DecoderProgressiveLight, DecoderUpConv)
from .lora import LoRAViT
from .model_utils import padding, unpadding
from .prompted_vit import PromptedVisionTransformer
from .vit import VisionTransformer
from .vit_adapter import ViTAdapter


class BALViTInternalFactory:
    @staticmethod
    def create_balvit_internal(settings):
        balvit_config = BALViTInternalFactory.derive_model_config(
            in_channels=settings.in_channels,
            n_cls=settings.n_classes,
            backbone=settings.vit_backbone,
            image_size=settings.image_size,
            new_patch_size=settings.patch_size,
            new_patch_stride=settings.patch_stride,
            conv_stem=settings.conv_stem,
            stem_base_channels=settings.stem_base_channels,
            stem_hidden_dim=settings.D_h,
            freeze_stem=settings.freeze_stem,
            skip_filters=settings.skip_filters,
            decoder=settings.decoder,
            up_conv_d_decoder=settings.D_h,
            up_conv_scale_factor=settings.patch_stride,
            num_decoder_layers=settings.num_decoder_layers,
            interpolate_h_to=settings.interpolate_h_to,
            interpolate_w_to=settings.interpolate_w_to,
            num_aux_heads=settings.num_aux_heads,
        )

        # These PEFT methods are exclusive to each other
        assert not (
            settings.num_prompt_token
            and settings.use_vit_adapter
            and settings.use_lora
            and settings.use_bev_adapter
        )

        # Add new options for custom locations of injectors and extractors
        balvit_config['interaction_indexes'] = settings.interaction_indexes
        balvit_config['include_injectors'] = settings.include_injectors
        balvit_config['include_extractors'] = settings.include_extractors
        balvit_config['num_resnet_blocks'] = settings.num_resnet_blocks

        if settings.num_prompt_token:
            # include prompt tuning
            if not (settings.prompt_type and settings.prompt_dropout):
                raise ValueError('Prompt parameters are not fully specified.')
            balvit_config['num_prompt_token'] = settings.num_prompt_token
            balvit_config['prompt_type'] = PromptedVisionTransformer.PromptType(settings.prompt_type)
            balvit_config['prompt_dropout'] = settings.prompt_dropout
        elif settings.use_vit_adapter:
            balvit_config['use_vit_adapter'] = settings.use_vit_adapter
            balvit_config['feature_aggregation_space'] = settings.feature_aggregation_space
        elif settings.use_bev_adapter:
            balvit_config['use_bev_adapter'] = settings.use_bev_adapter
            balvit_config['bev_adapter_mode'] = settings.bev_adapter_mode
            balvit_config['feature_aggregation_space'] = settings.feature_aggregation_space
            balvit_config['polar_grid_size'] = list(settings.polar_grid_size)
            balvit_config['polar_grid_size'][1] = round(settings.polar_grid_size[1] * settings.image_size[1] / settings.original_image_size[1])
            balvit_config['spatial_module'] = settings.spatial_module
            balvit_config['aggregate_features'] = settings.aggregate_features
            balvit_config['use_normalization_layers'] = settings.use_normalization_layers
            balvit_config['min_max_rv_norm'] = settings.min_max_rv_norm
            balvit_config['add_proj_embed'] = settings.add_proj_embed
            balvit_config['stride'] = settings.spm_stride
            balvit_config['dilation'] = settings.spm_dilation
            balvit_config['padding'] = settings.spm_padding
            balvit_config['bev_decoder'] = settings.bev_decoder
        elif settings.use_lora:
            balvit_config['use_lora'] = settings.use_lora
            balvit_config['lora_r'] = settings.lora_r
            balvit_config['lora_qkv'] = settings.lora_qkv
            balvit_config['lora_fc'] = settings.lora_fc
            balvit_config['lora_r_fc'] = settings.lora_r_fc

        balvit_config['dinov2_stem'] = ((settings.pretrained_model is not None) and ('dinov2' in settings.pretrained_model))
        balvit_config['init_values_b'] = 1 if ('depth' or 'dinov2' in settings.pretrained_model) else None
        return BALViTInternalFactory._create_balvit(balvit_config, settings.use_kpconv, settings.use_bev_adapter)

    @staticmethod
    def _create_balvit(
            model_cfg,
            use_kpconv=False,
            use_bev_adapter=False,
    ):
        model_cfg = model_cfg.copy()
        decoder_cfg = model_cfg.pop('decoder')
        decoder_cfg['n_cls'] = model_cfg['n_cls']

        encoder = BALViTInternalFactory._create_vit(model_cfg)
        decoder = BALViTInternalFactory._create_decoder(encoder, decoder_cfg)
    
        if use_kpconv:
            kpclassifier = KPClassifier(
                in_channels=decoder_cfg['d_decoder'],
                out_channels=decoder_cfg['d_decoder'],
                num_classes=model_cfg['n_cls'])
            if use_bev_adapter:
                bev_decoder_cfg = decoder_cfg.copy()
                bev_decoder_cfg['name'] = model_cfg['bev_decoder']
                bev_decoder = BALViTInternalFactory._create_bev_decoder(encoder, bev_decoder_cfg)
                model = RangeBevViT(encoder, decoder, bev_decoder, kpclassifier, n_cls=model_cfg['n_cls'], interpolate_h_to=model_cfg['interpolate_h_to'])
            else:
                model = BALViT_KPConv(encoder, decoder, kpclassifier, n_cls=model_cfg['n_cls'],
                                        interpolate_h_to=model_cfg['interpolate_h_to'], interpolate_w_to=model_cfg['interpolate_w_to'])
        else:
            # No BEV adapter support without KPConv
            model = BALViT_noKPConv(encoder, decoder, n_cls=model_cfg['n_cls'], interpolate_h_to=model_cfg['interpolate_h_to'], interpolate_w_to=model_cfg['interpolate_w_to'])

        return model

    @staticmethod
    def _create_vit(model_cfg):
        model_cfg = model_cfg.copy()
        model_cfg.pop('backbone')
        mlp_expansion_ratio = 4
        model_cfg['d_ff'] = mlp_expansion_ratio * model_cfg['d_model']

        new_patch_size = model_cfg.pop('new_patch_size')
        new_patch_stride = model_cfg.pop('new_patch_stride')

        if new_patch_size is not None:
            if new_patch_stride is None:
                new_patch_stride = new_patch_size
            model_cfg['patch_size'] = new_patch_size
            model_cfg['patch_stride'] = new_patch_stride

        # These PEFT methods are exclusimodel_e to each other
        assert not (
            model_cfg.get('use_vit_adapter', False)
            and model_cfg.get('num_prompt_token', False)
            and model_cfg.get('use_lora', False)
            and model_cfg.get('use_bev_adapter', False)
        )

        if "num_prompt_token" in model_cfg:
            model = PromptedVisionTransformer(**model_cfg)
        elif "use_vit_adapter" in model_cfg:
            model_cfg.pop("use_vit_adapter")
            model = ViTAdapter(**model_cfg)
        elif "use_lora" in model_cfg:
            model_cfg.pop("use_lora")
            model = LoRAViT(**model_cfg)
        elif "use_bev_adapter" in model_cfg:
            model_cfg.pop("use_bev_adapter")
            mode =  model_cfg.pop('bev_adapter_mode')
            model = BEVAdapter(**model_cfg)
        else:
            model = VisionTransformer(**model_cfg)

        return model

    @staticmethod
    def _create_decoder(encoder, decoder_cfg):
        decoder_cfg = decoder_cfg.copy()
        name = decoder_cfg.pop('name')
        decoder_cfg['d_encoder'] = encoder.d_model
        decoder_cfg['patch_size'] = encoder.patch_size

        if name == 'linear':
            decoder_cfg['patch_stride'] = encoder.patch_stride
            decoder = DecoderLinear(**decoder_cfg)
        elif name == 'up_conv':
            decoder_cfg['patch_stride'] = encoder.patch_stride
            decoder = DecoderUpConv(**decoder_cfg)
        elif name == 'progressive':
            decoder_cfg['patch_stride'] = encoder.patch_stride
            decoder = DecoderProgressive(**decoder_cfg)
        else:
            raise ValueError(f'Unknown decoder: {name}')
        return decoder
    
    @staticmethod
    def _create_bev_decoder(encoder, decoder_cfg):
        decoder_cfg = decoder_cfg.copy()
        name = decoder_cfg.pop('name')
        decoder_cfg['d_encoder'] = encoder.d_model
        decoder_cfg['patch_size'] = encoder.patch_size

        if name == 'progressive_light':
            decoder_cfg['patch_stride'] = encoder.patch_stride
            decoder = DecoderProgressiveLight(**decoder_cfg)
        else:
            raise ValueError(f'Unknown decoder: {name}')
        return decoder     

    @staticmethod
    def derive_model_config(
            in_channels,
            n_cls,
            backbone,
            image_size,
            new_patch_size,
            new_patch_stride,
            conv_stem,
            stem_base_channels,
            stem_hidden_dim,
            freeze_stem,
            skip_filters,
            decoder,
            up_conv_d_decoder,
            up_conv_scale_factor,
            num_decoder_layers=2,
            num_aux_heads=1,
            interpolate_h_to=None,
            interpolate_w_to=None,
    ) -> dict:
        if backbone == 'vit_small_patch16_384':
            n_heads = 6
            n_layers = 12
            patch_size = 16
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 384
        elif backbone == 'vit_base_patch16_384':
            n_heads = 12
            n_layers = 12
            patch_size = 16
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 768
        elif backbone == 'vit_large_patch16_384':
            n_heads = 16
            n_layers = 24
            patch_size = 16
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 1024
        elif backbone == 'vit_large_patch14_384':
            n_heads = 16
            n_layers = 24
            patch_size = 16
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 1024
        elif backbone == 'vit_base_patch14_384':
            n_heads = 12
            n_layers = 12
            patch_size = 16
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 768
        elif backbone == 'vit_small_patch14_384':
            n_heads = 6
            n_layers = 12
            patch_size = 14
            dropout = 0.0
            drop_path_rate = 0.1
            d_model = 384
        else:
            raise NameError('Not known ViT backbone.')

        # Decoder config
        if decoder == 'linear':
            decoder_cfg = {'n_cls': n_cls, 'name': 'linear'}
        elif decoder == 'up_conv':
            decoder_cfg = {
                'n_cls': n_cls, 'name': 'up_conv',
                'd_decoder': up_conv_d_decoder,  # hidden dim of the decoder
                'scale_factor': up_conv_scale_factor,  # scaling factor in the PixelShuffle layer
                'skip_filters': skip_filters,
                # channel dim of the skip connection (between the convolutional stem and the up_conv decoder)
            }
        elif decoder == 'progressive':
            decoder_cfg = {
                'n_cls': n_cls, 'name': 'progressive',
                'd_decoder': up_conv_d_decoder,  # hidden dim of the decoder
                'scale_factor': up_conv_scale_factor,  # scaling factor in the PixelShuffle layer
                'skip_filters': skip_filters,
                'num_decoder_layers': num_decoder_layers,
                'num_aux_heads': num_aux_heads,
                # channel dim of the skip connection (between the convolutional stem and the up_conv decoder)
            }

        if interpolate_h_to is not None and interpolate_w_to is not None:
            image_size = [interpolate_h_to, interpolate_w_to]
        elif interpolate_w_to:
            image_size = [image_size[0], interpolate_w_to]
        elif interpolate_h_to:
            image_size = [interpolate_h_to, image_size[-1]]

        # ViT encoder and stem config
        return {
            'backbone': backbone,
            'd_model': d_model,  # dim of features
            'decoder': decoder_cfg,
            'drop_path_rate': drop_path_rate,
            'dropout': dropout,
            'in_channels': in_channels,  # nb of channels for the 3D point projections
            'image_size': image_size,
            'n_cls': n_cls,
            'n_heads': n_heads,
            'n_layers': n_layers,
            'patch_size': patch_size,  # old patch size for the ViT encoder
            'new_patch_size': new_patch_size,  # new patch size for the ViT encoder
            'new_patch_stride': new_patch_stride,  # new patch stride for the ViT encoder
            'conv_stem': conv_stem,
            'stem_base_channels': stem_base_channels,
            'stem_hidden_dim': stem_hidden_dim,
            'freeze_stem': freeze_stem,
            'interpolate_h_to': interpolate_h_to,
            'interpolate_w_to': interpolate_w_to,
        }


class BALViT_noKPConv(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
        n_cls,
        interpolate_h_to = None,
        interpolate_w_to = None,
    ):
        super().__init__()
        self.n_cls = n_cls
        self.patch_size = encoder.patch_size
        self.patch_stride = encoder.patch_stride
        self.encoder = encoder
        self.decoder = decoder
        self.interpolate_h_to = interpolate_h_to
        self.interpolate_w_to = interpolate_w_to

    @torch.jit.ignore
    def no_weight_decay(self):
        def append_prefix_no_weight_decay(prefix, module):
            return set(map(lambda x: prefix + x, module.no_weight_decay()))

        nwd_params = append_prefix_no_weight_decay('encoder.', self.encoder).union(
            append_prefix_no_weight_decay('decoder.', self.decoder)
        )
        return nwd_params

    def forward(self, im, intermediate_features=False):
        if self.interpolate_h_to and self.interpolate_w_to:
            im = F.interpolate(im, size=(self.interpolate_h_to, self.interpolate_w_to), mode="bilinear", align_corners=False)
        elif self.interpolate_h_to:
            im = F.interpolate(im, size=(self.interpolate_h_to, im.shape[-1]), mode="bilinear", align_corners=False)
        elif self.interpolate_w_to:
            im = F.interpolate(im, size=(im.shape[-2], self.interpolate_w_to), mode="bilinear", align_corners=False)

        H_ori, W_ori = im.size(2), im.size(3)
        im = padding(im, self.patch_size)
        H, W = im.size(2), im.size(3)

        x, skip, patch_embed = self.encoder(im, return_features=True) # x.shape = [16, 577, 384]

        # remove CLS tokens for decoding
        num_extra_tokens = 1
        x = x[:, num_extra_tokens:] # x.shape = [16, 576, 384]

        feats = self.decoder(x, (H, W), skip) # feats.shape = [16, 17, 24, 24]
        feats = F.interpolate(feats, size=(H, W), mode='bilinear')
        feats = unpadding(feats, (H_ori, W_ori)) # feats.shape = [16, 17, 384, 384]

        if intermediate_features:
            return feats, patch_embed
        return feats


class RangeBevViTP_noKPConv(BALViT_noKPConv):
    def __init__(
        self,
        encoder,
        decoder,
        n_cls,
        interpolate_h_to = None,
    ):
        super(RangeBevViTP_noKPConv, self).__init__(encoder, decoder, n_cls, interpolate_h_to)

    def forward_2d_features(self, rv,  px, py, pxyz, polar_xyz=None, polar_xyz_org=None, polar_grid_ind=None, no_points=None, intermediate_features=False):
        rv_H_ori, rv_W_ori = rv.size(2), rv.size(3)
        rv = padding(rv, self.patch_size)
        rv_H, rv_W = rv.size(2), rv.size(3)

        x, skip, patch_embed = self.encoder(rv,  px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points)

        if not isinstance(x, list):
            num_extra_tokens = 1
            x = x[:, num_extra_tokens:] # x.shape = [16, 576, 384]
            feats = self.decoder(x, (rv_H, rv_W), skip)
            feats = F.interpolate(feats, size=(rv_H_ori, rv_W_ori), mode='bilinear', align_corners=False)
            feats = unpadding(feats, (rv_H_ori, rv_W_ori))

        else:
            feats = self.decoder(x, (rv_H, rv_W), skip)
            # not necessary but well
            for i in range(len(feats)):
                feats[i] = F.interpolate(feats[i], size=(rv_H_ori, rv_W_ori), mode='bilinear', align_corners=False)
                feats[i] = unpadding(feats[i], (rv_H_ori, rv_W_ori))

        if intermediate_features:
                return feats, patch_embed
        return feats


    def forward(self, im, px, py, pxyz, pknn, num_points, polar_xyz, polar_grid_ind, no_points, polar_xyz_org=None, intermediate_features=False):
        # Interpolate to H # remvoed for now
        # if self.interpolate_h_to:
        #     im = F.interpolate(im, size=(self.interpolate_h_to, im.shape[-1]), mode="bilinear", align_corners=False)

        if intermediate_features:
            mask2d, patch_embed = self.forward_2d_features(im, px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points, intermediate_features=intermediate_features)
        else:
            mask2d = self.forward_2d_features(im, px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points)

        if intermediate_features:
            return None, mask2d, patch_embed
        return None, mask2d
