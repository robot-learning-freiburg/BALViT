import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from balvit.models.vit_adapter.vit_adapter import ViTAdapter
from balvit.models.vit_adapter.vit_adapter_modules import (
    BALViTSpatialPriorModule, InteractionBlockWithClsBALViT,
    get_reference_points)

from .bev_pointnet import BEVPointNet


class BEVAdapter(ViTAdapter):
    def __init__(
            self,
            image_size,
            conv_inplane=64,
            in_channels=3,
            n_points=4,
            deform_num_heads=6,
            init_values=0.,
            interaction_indexes=[[0, 5], [6, 11], [12, 17], [18, 23]],  # could be a hyperparameter
            with_cffn=True,
            cffn_ratio=0.25,
            deform_ratio=1.0,
            add_vit_feature=False,
            use_extra_extractor=True,
            feature_aggregation_space='',
            polar_grid_size = (480, 68, 32),
            remap_bev=True,
            act_remap_conv=True,
            aggregate_features=True,
            spatial_module = 'BEVSPM',
            include_injectors = [True, True, True, True],
            include_extractors = [True, True, True, True],
            use_normalization_layers = False,
            min_max_rv_norm = False,
            *args, **kwargs
    ):
        super().__init__(image_size, in_channels, conv_inplane, n_points, deform_num_heads, init_values, interaction_indexes,
                         with_cffn, cffn_ratio, deform_ratio, (feature_aggregation_space!=''), use_extra_extractor,
                         feature_aggregation_space, include_injectors=include_injectors,
                         include_extractors=include_extractors,*args, **kwargs)

        point_feat_embed = 512

        self.polar_grid_size =  polar_grid_size # (480, 68, 32) with (480, 360, 32), reduced version: (320, 240, 32)

        self.bev_pointnet = BEVPointNet(
            feat_dim=9,
            out_feat_dim=point_feat_embed,
            max_num_points_to_encode=64,
            polar_grid_size=self.polar_grid_size,  
        )

        self.patch_size_bev = (8, 2) # compression achieved in stem! was 16, 2
        self.round = (polar_grid_size[0] // 64) * 64, (polar_grid_size[1] // 8) * 8 # needs to be divible by 8
        self.remap_bev = remap_bev
        if remap_bev:
            self.patch_size_bev = (4, 4)
            self.act_remap_conv = act_remap_conv
            if self.act_remap_conv:
                self.remap_conv = nn.Conv2d(in_channels=self.polar_grid_size[0], out_channels=self.polar_grid_size[2], kernel_size=1)
            self.round = polar_grid_size[0], (polar_grid_size[1] // 32) * 32 # needs to be divible by 8

        if spatial_module == 'BEVSPM':
            self.spm = BALViTSpatialPriorModule(
                input_dim=point_feat_embed,
                inplanes=point_feat_embed // 4,
                embed_dim=384,
                compression=self.patch_size_bev,
                spatial_dim=self.round,
                stride=kwargs['stride'],
                padding=kwargs['padding'],
                dilation=kwargs['dilation']
            )
        else:
            raise ValueError(f"Invalid spatial module: {spatial_module}")

        self.spm.apply(self._init_weights)
        self.aggregate_features = aggregate_features

        self.interactions = nn.Sequential(*[
            InteractionBlockWithClsBALViT(dim=self.d_model, num_heads=deform_num_heads, n_points=n_points,
                                    init_values=init_values, drop_path=self.drop_path_rate,
                                    norm_layer=partial(nn.LayerNorm, eps=1e-6), with_cffn=False,
                                    cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                                    extra_extractor=((True if i == len(interaction_indexes) - 1 else False) and use_extra_extractor),
                                    include_injector=include_injectors[i], include_extractor=include_extractors[i])
            for i in range(len(interaction_indexes))
        ])

        self.min_max_rv_norm = min_max_rv_norm
        if use_normalization_layers:
            self.range_view_normalization = nn.LayerNorm(normalized_shape=(1536, 384)) # hardcoded for default Vit!
            self.bev_normalization = nn.LayerNorm(normalized_shape=(point_feat_embed, self.polar_grid_size[0], self.polar_grid_size[1]))
        else:
            self.range_view_normalization = None
            self.bev_normalization = None
        embed_dim = kwargs.get('embed_dim', 384)
        if kwargs.get('add_proj_embed', False):
            self.proj_embed = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim * 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1)
        )
        else:
            self.proj_embed = nn.Identity()

    def rv_embbedings(self, rv_embed, H_rv, W_rv):
        interpolated_rv_embed = F.interpolate(rv_embed, size=(H_rv, W_rv), mode='bilinear', align_corners=False)
        return self.proj_embed(interpolated_rv_embed).flatten(2).transpose(1, 2)

    def bev_embbedings(self, bev_embed, H_bev, W_bev):
        interpolated_rv_embed = F.interpolate(bev_embed, size=(H_bev, W_bev), mode='bilinear', align_corners=False)
        return self.proj_embed(interpolated_rv_embed).flatten(2).transpose(1, 2)        

    def forward(self, range_view, px, py, pxyz, polar_xyz, polar_xyz_org, polar_xy_grid, no_points, intermediate_features=False):
        # range_view: [B, 5, H, W]
        # polar_xyz: [B, N, 3]
        # polar_xy_grid: [B, N, 2]
        B, _, RV_H, RV_W = range_view.shape
        H_rv = RV_H // self.patch_size[0]
        W_rv = RV_W // self.patch_size[1]

        pxyz_embed = self.get_pos3embed(pxyz, no_points)
        polar_pxyz_embed = self.get_pos3embed(polar_xyz_org, no_points)
        rv_embed = self.get_rv_pos3embed(pxyz_embed, px, py, no_points, RV_H, RV_W, mode='max')
        rv_embeddings = self.rv_embbedings(rv_embed, H_rv, W_rv)

        # Patch Embedding forward
        x_rv, skip, patch_embed = self.get_input_embeddings(range_view)
        cls, x_rv = x_rv[:, :1, :], x_rv[:, 1:, :]
        
        # Adding 3D positing encoding
        x_rv = x_rv + rv_embeddings        

        _, _, flatten_dim = x_rv.shape

        bev_feat = self.bev_pointnet(polar_xyz, polar_xy_grid, no_points)  # [B, embed_dim, BEV_r, BEV_theta]
        BEV_H, BEV_W = bev_feat.shape[2], bev_feat.shape[3]


        # SPM forward
        bev_embed = self.get_bev_pos3embed(polar_pxyz_embed, polar_xy_grid, no_points, BEV_H, BEV_W, mode='max')
        bev_feat = F.interpolate(bev_feat, size=self.round, mode='bilinear', align_corners=False)
        
        outs = self.spm(bev_feat, return_bev_shapes=True)
        if len(outs) == 4:
            c1, c2, c3, c4 = outs
            bev_shapes = None
        else:
            c1, c2, c3, c4 = outs[0] 
            bev_shapes = outs[1]
            
        c2, c3, c4 = self._add_pos3embed([c2, c3, c4], bev_embed, bev_shapes)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c_org = torch.cat([c2, c3, c4], dim=1)

        # Normalize BEV and Range view features before doing anything
        if self.bev_normalization is not None:
            c = self.bev_normalization(c_org)
        elif self.min_max_rv_norm:
            c = (c_org - x_rv.min()) / (x_rv.max() - x_rv.min())
        else:
            c = c_org

        if self.range_view_normalization is not None:
            x = self.range_view_normalization(x_rv)
        else:
            x = x_rv
            
        deform_attn_inputs1, deform_attn_inputs2 = deform_inputs_for_bev(bev_feat, range_view, self.patch_size_bev, self.patch_size, bev_shapes)

        B, _, BEV_H, BEV_W = bev_feat.shape
        H_adapter = BEV_H // self.patch_size_bev[0]
        W_adapter = BEV_W // 2
        # Interaction
        outs = {}
        for i, layer in enumerate(self.interactions):
            indices = self.interaction_indexes[i]
            if indices == [0, 5]:
                x_name = "x1"
            elif indices == [6, 11]:
                x_name = "x2"
            elif indices == [12, 17]:
                x_name = "x3"
            else:
                x_name = "x4"
            x, c, cls = layer(x, c, cls,
                              self.blocks[indices[0]:indices[-1] + 1],
                              deform_attn_inputs1, deform_attn_inputs2, H_adapter, W_adapter)

            outs[x_name] = x.transpose(1, 2).view(B, flatten_dim, H_rv, W_rv).contiguous()

        # split & reshape based on prior reference points
        c2 = c[:, 0:c2.size(1), :]
        c3 = c[:, c2.size(1):c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1):, :]

        c2 = c2.transpose(1, 2).view(B, flatten_dim, deform_attn_inputs1[1][:, 0][0],
                                     deform_attn_inputs1[1][:, 1][0]).contiguous()
        c3 = c3.transpose(1, 2).view(B, flatten_dim, deform_attn_inputs1[1][:, 0][1],
                                     deform_attn_inputs1[1][:, 1][1]).contiguous()
        c4 = c4.transpose(1, 2).view(B, flatten_dim, deform_attn_inputs1[1][:, 0][2],
                                     deform_attn_inputs1[1][:, 1][2]).contiguous()
        # c1 = self.up(c2) + c1

        x1 = outs.get("x1", None)
        x2 = outs.get("x2", None)
        x3 = outs.get("x3", None)
        x4 = outs.get("x4", None)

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
            f_all = f_all.view(B, flatten_dim, -1).transpose(1, 2)
        else:
            f_all = [f4, f3, f2, f1]
            
        c_all = [c4, c3, c2, c1]
        return f_all, c_all, skip, [patch_embed, c, x_rv], self.polar_grid_size

    def _add_pos3embed(self, c, pos3embed, shapes):
        embeded_c = []
        for i in range(len(c)):
            embeded_c.append(c[i] + self.bev_embbedings(pos3embed, shapes[i][0], shapes[i][1]))
            
        return embeded_c

    def get_rv_pos3embed(self, pos, px, py, no_points, H, W, mode='max'):
        start_idx = 0
        batch_embed = []
        
        px_ind = ((px / 2.0) + 0.5) * W
        s = torch.max(px_ind)
        k = torch.min(px_ind)
        px_ind = torch.floor(px_ind).to(torch.int32)
        px_ind = torch.clamp(px_ind, min=0, max=W - 1)
        
        py_ind = ((py / 2.0) + 0.5) * H
        py_ind = torch.floor(py_ind).to(torch.int32)
        py_ind = torch.clamp(py_ind, min=0, max=H - 1)
        
        for bs in range(len(no_points)):
            end_idx = start_idx + no_points[bs]
            py_ind_bs = py_ind[start_idx:end_idx]
            px_ind_bs = px_ind[start_idx:end_idx]
            pos_embed_rv = torch.zeros((H, W, pos.shape[1]), device=pos.device) 
            pos_embed_rv[py_ind_bs, px_ind_bs] = pos[start_idx:end_idx]
            pos_embed_rv = pos_embed_rv.permute(2, 0, 1)
            batch_embed.append(pos_embed_rv)
            start_idx = end_idx
            
        batch_embed = torch.stack(batch_embed, dim=0)
        return batch_embed
    
    def get_bev_pos3embed(self, pos, polar_grid_ind, no_points, H, W, mode='max'):
        start_idx = 0
        batch_embed = []
        
        for bs in range(len(no_points)):
            end_idx = start_idx + no_points[bs]
            py_ind_bs = polar_grid_ind[start_idx:end_idx, 0]
            px_ind_bs = polar_grid_ind[start_idx:end_idx, 1]
            pos_embed_rv = torch.zeros((H, W, pos.shape[1]), device=pos.device) 
            pos_embed_rv[py_ind_bs, px_ind_bs] = pos[start_idx:end_idx]
            pos_embed_rv = pos_embed_rv.permute(2, 0, 1)
            batch_embed.append(pos_embed_rv)
            start_idx = end_idx
            
        batch_embed = torch.stack(batch_embed, dim=0)
        return batch_embed

    def get_pos3embed(self, pos, no_points):
        start_idx = 0
        batch_pos_embed = []
        for bs in range(len(no_points)):
            end_idx = start_idx + no_points[bs]
            posembed = pos3embed(pos[start_idx:end_idx], num_pos_feats=128, temperature=10000)
            batch_pos_embed.append(posembed)
            start_idx = end_idx
            
        batch_pos_embed = torch.concat(batch_pos_embed, dim=0)
        return batch_pos_embed
        
def pos3embed(pos, num_pos_feats=128, temperature=10000):
    temperature = 1000.0

    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_z = pos[..., 2, None] / dim_t

    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_z = torch.stack((pos_z[..., 0::2].sin(), pos_z[..., 1::2].cos()), dim=-1).flatten(-2)

    posemb = torch.cat((pos_y, pos_x, pos_z), dim=-1)
    return posemb


def deform_inputs_for_bev(bev, rv, patch_size_bev, patch_size, bev_shapes=None):
    """
    Modified deform_inputs for BEV
    """

    _, _, h, w = bev.shape  # (480, 68), (320, 48)
    
    if bev_shapes is None:
        # reduction through stem
        h = h // (patch_size_bev[0] // 2)
        w = w // (patch_size_bev[1] // 2)

        _, _, hr, wr = rv.shape  # (64, 480)
        spatial_shapes = torch.as_tensor([(h // 2, w // 2),
                                        (h // 4, w // 4),
                                        (h // 8, w // 8)],
                                        dtype=torch.long, device=bev.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        reference_points = get_reference_points([(hr // patch_size[0], wr // patch_size[1])], bev.device)
        deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

        spatial_shapes = torch.as_tensor([(hr // patch_size[0], wr // patch_size[1])], dtype=torch.long, device=bev.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        reference_points = get_reference_points([(h // 2, w // 2),
                                                (h // 4, w // 4),
                                                (h // 8, w // 8)], bev.device)
        deform_inputs2 = [reference_points, spatial_shapes, level_start_index]
    
    else:
        _, _, hr, wr = rv.shape  # (64, 480)
        spatial_shapes = torch.as_tensor([(h, w) for (h, w) in bev_shapes],
                                        dtype=torch.long, device=bev.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        reference_points = get_reference_points([(hr // patch_size[0], wr // patch_size[1])], bev.device)
        deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

        spatial_shapes = torch.as_tensor([(hr // patch_size[0], wr // patch_size[1])], dtype=torch.long, device=bev.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        reference_points = get_reference_points([(h, w) for (h, w) in bev_shapes], bev.device)
        deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2

