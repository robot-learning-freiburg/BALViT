import math
import logging
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import normal_
from timm.layers import trunc_normal_

from .ops.modules import MSDeformAttn
from .vit_adapter_modules import (
    BALViTSpatialPriorModule,
    InteractionBlockWithCls,
    deform_inputs_for_rangeview,
)
from balvit.models.vit import VisionTransformer


logger = logging.getLogger(__name__)


class ViTAdapter(VisionTransformer):
    def __init__(
            self,
            image_size,
            in_channels=3,
            conv_inplane=64,
            n_points=4,
            deform_num_heads=6,
            init_values=0.,
            interaction_indexes=[[0, 5], [6, 11], [12, 17], [18, 23]],  # could be a hyperparameter
            with_cffn=True,
            cffn_ratio=0.25,
            deform_ratio=1.0,
            add_vit_feature=True,
            use_extra_extractor=True,
            feature_aggregation_space='C',
            aggregate_features=True,
            include_injectors=[True, True, True, True],
            include_extractors=[True, True, True],
            *args, **kwargs
    ):

        logger.info("Creating ViT-Adapter")
        logger.info(f"Feature aggregation space: {feature_aggregation_space}")

        super().__init__(image_size=image_size, channels= in_channels, *args, **kwargs)
        self.aggregate_features = aggregate_features

        # self.num_classes = 80
        # self.cls_token = None
        self.num_block = len(self.blocks)
        self.pretrain_size = image_size
        self.interaction_indexes = interaction_indexes
        self.add_vit_feature = add_vit_feature
        self.feature_aggregation_space = feature_aggregation_space
        embed_dim = self.d_model

        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.spm = BALViTSpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim, input_dim=in_channels)

        self.interactions = nn.Sequential(*[
            InteractionBlockWithCls(dim=embed_dim, num_heads=deform_num_heads, n_points=n_points,
                                    init_values=init_values, drop_path=self.drop_path_rate,
                                    norm_layer=partial(nn.LayerNorm, eps=1e-6), with_cffn=with_cffn,
                                    cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                                    extra_extractor=((True if i == len(interaction_indexes) - 1 else False) and use_extra_extractor),
                                    include_injector=include_injectors[i], include_extractor=include_extractors[i])
            for i in range(len(interaction_indexes))
        ])

        self.up = nn.ConvTranspose2d(embed_dim, embed_dim, 2, 2)
        self.norm1 = nn.SyncBatchNorm(embed_dim)
        self.norm2 = nn.SyncBatchNorm(embed_dim)
        self.norm3 = nn.SyncBatchNorm(embed_dim)
        self.norm4 = nn.SyncBatchNorm(embed_dim)

        self.up.apply(self._init_weights)
        self.spm.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        normal_(self.level_embed)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _get_pos_embed(self, pos_embed, H, W):
        pos_embed = pos_embed.reshape(
            1, self.pretrain_size[0] // 16, self.pretrain_size[1] // 16, -1).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, size=(H, W), mode='bicubic', align_corners=False).\
            reshape(1, -1, H * W).permute(0, 2, 1)
        return pos_embed

    def _init_deform_weights(self, m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return c2, c3, c4

    def forward(self, rv_img, args=None, return_features=False):
        B, _, H, W = rv_img.shape

        # SPM forward
        outs, spm_shapes = self.spm(rv_img, True)
        c1, c2, c3, c4 = outs
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)

        # Patch Embedding forward
        x, skip, patch_embed = self.get_input_embeddings(rv_img)
        cls, x = x[:, :1, :], x[:, 1:, :]

        _, _, flatten_dim = x.shape

        deform_inputs1, deform_inputs2 = deform_inputs_for_rangeview(rv_img, 
                                                                     patch_size=self.patch_size, 
                                                                     spm_shapes=spm_shapes)

        H_adapter = H // self.patch_size[0]
        W_adapter = W // self.patch_size[1]

        # Interaction
        outs = {}
        for i, layer in enumerate(self.interactions):
            indexes = self.interaction_indexes[i]
            if indexes == [0, 5]:
                x_name = "x1"
            elif indexes == [6, 11]:
                x_name = "x2"
            elif indexes == [12, 17]:
                x_name = "x3"
            else:
                x_name = "x4"
            x, c, cls = layer(x, c, cls,
                              self.blocks[indexes[0]:indexes[-1] + 1],
                         deform_inputs1, deform_inputs2, H_adapter, W_adapter)

            # Note: H, W are used only in the extractor layer to reshape the 
            #   flatten multi-scaled features

            outs[x_name] = x.transpose(1, 2).view(B, flatten_dim, H_adapter, W_adapter).contiguous()

        # Split & Reshape
        c2 = c[:, 0:c2.size(1), :]
        c3 = c[:, c2.size(1):c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1):, :]

        c2 = c2.transpose(1, 2).view(B, flatten_dim, H_adapter, W_adapter).contiguous()
        c3 = c3.transpose(1, 2).view(B, flatten_dim, H_adapter // 2, W_adapter // 2).contiguous()
        c4 = c4.transpose(1, 2).view(B, flatten_dim, H_adapter // 4, W_adapter // 4).contiguous()
        c1 = self.up(c2) + c1

        x1 = outs.get("x1", None)
        x2 = outs.get("x2", None)
        x3 = outs.get("x3", None)
        x4 = outs.get("x4", None)

        #print(x1.shape, c1.shape, x2.shape, c2.shape, x3.shape, c3.shape, x4.shape, c4.shape)

        if self.add_vit_feature and self.feature_aggregation_space == 'C': # standard setting for vit_adapter
            if x2 is not None:
                if x1 is not None:
                    x1 = F.interpolate(x1, size=x1.shape[2:], mode='bilinear', align_corners=False)
                    scaled_c1 = F.interpolate(c1, size=x1.shape[2:], mode='bilinear', align_corners=False)
                    x1 = scaled_c1 + x1
                if x3 is not None:
                    x3 = F.interpolate(x3, size=x3.shape[2:], mode='bilinear', align_corners=False)
                    scaled_c3 = F.interpolate(c3, size=x3.shape[2:], mode='bilinear', align_corners=False)
                    x3 = scaled_c3 + x3
                if x4 is not None:
                    x4 = F.interpolate(x4, size=x4.shape[2:], mode='bilinear', align_corners=False)
                    scaled_c4 = F.interpolate(c4, size=x4.shape[2:], mode='bilinear', align_corners=False)
                    x4 = scaled_c4 + x4

                scaled_c2 = F.interpolate(c2, size=x2.shape[2:], mode='bilinear', align_corners=False)
                x2 = scaled_c2 + x2

        elif self.add_vit_feature and self.feature_aggregation_space == 'X':
             # Merge all features (by interpolation, and summing afterwards)
            if x1 is not None:
                scaled_c1 = F.interpolate(c1, size=x1.shape[2:], mode='bilinear', align_corners=False)
                x1 = scaled_c1 + x1
            if x2 is not None:
                scaled_c2 = F.interpolate(c2, size=x2.shape[2:], mode='bilinear', align_corners=False)
                x2 = scaled_c2 + x2
            if x3 is not None:
                scaled_c3 = F.interpolate(c3, size=x3.shape[2:], mode='bilinear', align_corners=False)
                x3 = scaled_c3 + x3
            if x4 is not None:
                scaled_c4 = F.interpolate(c4, size=x4.shape[2:], mode='bilinear', align_corners=False)
                x4 = scaled_c4 + x4

        # Note: c2 is the main scale (c3 and c4 are to be interpolated to c2's size)

        #if self.add_vit_feature and self.feature_aggregation_space == 'C' and outs.get("x2", None) is not None:
            #x2 = outs.get("x2", None)
            #x1 = F.interpolate(outs.get("x1", None), scale_factor=4, mode='bilinear', align_corners=False)
            #x3 = F.interpolate(outs.get("x3", None), scale_factor=0.5, mode='bilinear', align_corners=False)
            #x4 = F.interpolate(outs.get("x4", None), scale_factor=0.25, mode='bilinear', align_corners=False)
            #c1, c2, c3, c4 = c1 + x1, c2 + x2, c3 + x3, c4 + x4

        # Merge all features (by interpolation, and summing afterwards)
        #scaled_c1 = F.interpolate(c1, scale_factor=0.5, mode='bilinear', align_corners=False)
        #scaled_c2 = c2  # No need to interpolate
        #scaled_c3 = F.interpolate(c3, scale_factor=2, mode='bilinear', align_corners=False)
        #scaled_c4 = F.interpolate(c4, scale_factor=4, mode='bilinear', align_corners=False)

        #if self.add_vit_feature and self.feature_aggregation_space == 'X':
        #    x1 = outs.get("x1", None)
        #    x2 = outs.get("x2", None)
        #    x3 = outs.get("x3", None)
        #    x4 = outs.get("x4", None)
        #    if x1 is not None:
        #        scaled_c1 = scaled_c1 + x1
        #    if x2 is not None:
        #        scaled_c2 = scaled_c2 + x2
        #    if x3 is not None:
        #        scaled_c3 = scaled_c3 + x3
        #    if x4 is not None:
        #        scaled_c4 = scaled_c4 + x4

        # Final Norm
        #f1 = self.norm1(scaled_c1)
        #f2 = self.norm2(scaled_c2)
        #f3 = self.norm3(scaled_c3)
        #f4 = self.norm4(scaled_c4)

        #f_all = f1 + f2 + f3 + f4
        #f_all = torch.cat([cls, f_all.view(B, flatten_dim, -1).transpose(1, 2)], dim=1)

        #if return_features:
        #    return f_all, skip, patch_embed

        #return f_all, skip, None  # x.shape = [16, 577, 384]


        # Final Norm
        if x1 is not None:
            f1 = self.norm1(x1)
        else:
            f1 = 0
        if x2 is not None:
            f2 = self.norm2(x2)
        else:
            f2 = 0
        if x3 is not None:
            f3 = self.norm3(x3)
        else:
            f3 = 0
        if x4 is not None:
            f4 = self.norm4(x4)
        else:
            f4 = 0

        if self.aggregate_features:
            f_all = f1 + f2 + f3 + f4
        else:
            f_all = f4
            skip = [f2, f1, skip]
        f_all = torch.cat([cls, f_all.view(B, flatten_dim, -1).transpose(1, 2)], dim=1) # Needs to be [2, 1537, 384]

        if return_features:
            return f_all, skip, patch_embed

        return f_all, skip, None  # x.shape = [16, 577, 384]
