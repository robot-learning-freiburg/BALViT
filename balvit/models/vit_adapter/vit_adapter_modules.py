from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from timm.layers import DropPath

from .ops.modules import MSDeformAttn


def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device))
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


def deform_inputs(x):
    bs, c, h, w = x.shape
    spatial_shapes = torch.as_tensor([(h // 8, w // 8),
                                      (h // 16, w // 16),
                                      (h // 32, w // 32)],
                                     dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 16, w // 16)], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor(
        [(h // 16, w // 16)], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 8, w // 8),
                                             (h // 16, w // 16),
                                             (h // 32, w // 32)], x.device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


def deform_inputs_for_rangeview(x, patch_size, spm_shapes=None):
    """
    Modified deform_inputs for RangeViT
    """
    _, _, h, w = x.shape
    if spm_shapes is None:
        spatial_shapes = torch.as_tensor([(h // 2, w // 8),
                                        (h // 4, w // 16),
                                        (h // 8, w // 32)],
                                        dtype=torch.long, device=x.device)
    else:
        spatial_shapes = torch.as_tensor([(h, w) for (h, w) in spm_shapes], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // patch_size[0], w // patch_size[1])], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor([(h // patch_size[0], w // patch_size[1])], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    if spm_shapes is None:
        reference_points = get_reference_points([(h // 2, w // 8),
                                                (h // 4, w // 16),
                                                (h // 8, w // 32)], x.device)
    else:
         reference_points = get_reference_points([(h, w) for (h, w) in spm_shapes], x.device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class ConvFFNBALViT(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConvBALViT(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        
    def forward(self, x, H, W):
        B, _, C = x.shape

        x1_range = (None, H * W)
        x2_range = (x1_range[1], x1_range[1] + H // 2 * W // 2)
        x3_range = (x2_range[1], None)

        x1 = x[:, x1_range[0]: x1_range[1], :].transpose(1, 2).view(B, C, H, W).contiguous()
        x2 = x[:, x2_range[0]: x2_range[1], :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x3 = x[:, x3_range[0]: x3_range[1], :].transpose(1, 2).view(B, C, H // 4, W // 4).contiguous()

        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x

class DWConvBALViT(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        
    def forward(self, x, H, W):
        B, _, C = x.shape

        x1_range = (None, H * W)
        x2_range = (x1_range[1], x1_range[1] + H // 2 * W)
        x3_range = (x2_range[1], None)

        x1 = x[:, x1_range[0]: x1_range[1], :].transpose(1, 2).view(B, C, H, W).contiguous()
        x2 = x[:, x2_range[0]: x2_range[1], :].transpose(1, 2).view(B, C, H // 2, W).contiguous()
        x3 = x[:, x3_range[0]: x3_range[1], :].transpose(1, 2).view(B, C, H // 2, W).contiguous()

        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x

class ExtractorBALViT(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 with_cffn=True, cffn_ratio=0.25, drop=0., drop_path=0.,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), with_cp=False):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(d_model=dim, n_levels=n_levels, n_heads=num_heads,
                                 n_points=n_points, ratio=deform_ratio)
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFNBALViT(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):

        def _inner_forward(query, feat):

            attn = self.attn(self.query_norm(query), reference_points,
                             self.feat_norm(feat), spatial_shapes,
                             level_start_index, None)
            query = query + attn

            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class Extractor(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 with_cffn=True, cffn_ratio=0.25, drop=0., drop_path=0.,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), with_cp=False):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(d_model=dim, n_levels=n_levels, n_heads=num_heads,
                                 n_points=n_points, ratio=deform_ratio)
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):

        def _inner_forward(query, feat):

            attn = self.attn(self.query_norm(query), reference_points,
                             self.feat_norm(feat), spatial_shapes,
                             level_start_index, None)
            query = query + attn

            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class Injector(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), init_values=0., with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(d_model=dim, n_levels=n_levels, n_heads=num_heads,
                                 n_points=n_points, ratio=deform_ratio)
        self.gamma = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index):

        def _inner_forward(query, feat):

            attn = self.attn(self.query_norm(query), reference_points,
                             self.feat_norm(feat), spatial_shapes,
                             level_start_index, None)
            return query + self.gamma * attn

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class InteractionBlock(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 drop=0., drop_path=0., with_cffn=True, cffn_ratio=0.25, init_values=0.,
                 deform_ratio=1.0, extra_extractor=False, with_cp=False, 
                 include_injector=True, include_extractor=True):
        super().__init__()

        if include_injector:
            self.injector = Injector(dim=dim, n_levels=3, num_heads=num_heads, init_values=init_values,
                                    n_points=n_points, norm_layer=norm_layer, deform_ratio=deform_ratio,
                                    with_cp=with_cp)
        else:
            self.injector = None
        
        if include_extractor:
            self.extractor = Extractor(dim=dim, n_levels=1, num_heads=num_heads, n_points=n_points,
                                    norm_layer=norm_layer, deform_ratio=deform_ratio, with_cffn=with_cffn,
                                    cffn_ratio=cffn_ratio, drop=drop, drop_path=drop_path, with_cp=with_cp)
        else:
            self.extractor = None
        
        if extra_extractor:
            self.extra_extractors = nn.Sequential(*[
                Extractor(dim=dim, num_heads=num_heads, n_points=n_points, norm_layer=norm_layer,
                          with_cffn=with_cffn, cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                          drop=drop, drop_path=drop_path, with_cp=with_cp)
                for _ in range(2)
            ])
        else:
            self.extra_extractors = None

    def forward(self, x, c, blocks, deform_inputs1, deform_inputs2, H, W):
        if self.injector is not None:
            x = self.injector(query=x, reference_points=deform_inputs1[0],
                            feat=c, spatial_shapes=deform_inputs1[1],
                            level_start_index=deform_inputs1[2])
            for idx, blk in enumerate(blocks):
                x = blk(x)
        
        if self.extractor is not None:
            c = self.extractor(query=c, reference_points=deform_inputs2[0],
                            feat=x, spatial_shapes=deform_inputs2[1],
                            level_start_index=deform_inputs2[2], H=H, W=W)
            
        if self.extra_extractors is not None:
            for extractor in self.extra_extractors:
                c = extractor(query=c, reference_points=deform_inputs2[0],
                              feat=x, spatial_shapes=deform_inputs2[1],
                              level_start_index=deform_inputs2[2], H=H, W=W)
        return x, c


class InteractionBlockWithCls(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 drop=0., drop_path=0., with_cffn=True, cffn_ratio=0.25, init_values=0.,
                 deform_ratio=1.0, extra_extractor=False, with_cp=False,
                 include_injector=True, include_extractor=True):
        super().__init__()

        if include_injector:
            self.injector = Injector(dim=dim, n_levels=3, num_heads=num_heads, init_values=init_values,
                                    n_points=n_points, norm_layer=norm_layer, deform_ratio=deform_ratio,
                                    with_cp=with_cp)
        else:
            self.injector = None

        if include_extractor:
            self.extractor = Extractor(dim=dim, n_levels=1, num_heads=num_heads, n_points=n_points,
                                    norm_layer=norm_layer, deform_ratio=deform_ratio, with_cffn=with_cffn,
                                    cffn_ratio=cffn_ratio, drop=drop, drop_path=drop_path, with_cp=with_cp)
        else:
            self.extractor = None
        
        if extra_extractor:
            self.extra_extractors = nn.Sequential(*[
                Extractor(dim=dim, num_heads=num_heads, n_points=n_points, norm_layer=norm_layer,
                          with_cffn=with_cffn, cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                          drop=drop, drop_path=drop_path, with_cp=with_cp)
                for _ in range(2)
            ])
        else:
            self.extra_extractors = None

    def forward(self, x, c, cls, blocks, deform_inputs1, deform_inputs2, H, W):
        if self.injector is not None:
            # cross attention
            x = self.injector(query=x, reference_points=deform_inputs1[0],
                            feat=c, spatial_shapes=deform_inputs1[1],
                            level_start_index=deform_inputs1[2])
            x = torch.cat((cls, x), dim=1)

            for idx, blk in enumerate(blocks):
                # x = blk(x, H, W)
                x = blk(x)  # for RangeViT
            cls, x = x[:, :1, ], x[:, 1:, ]

        if self.extractor is not None:
            # cross-attention
            c = self.extractor(query=c, reference_points=deform_inputs2[0],
                            feat=x, spatial_shapes=deform_inputs2[1],
                            level_start_index=deform_inputs2[2], H=H, W=W)
        if self.extra_extractors is not None:
            for extractor in self.extra_extractors:
                c = extractor(query=c, reference_points=deform_inputs2[0],
                              feat=x, spatial_shapes=deform_inputs2[1],
                              level_start_index=deform_inputs2[2], H=H, W=W)
        return x, c, cls

class InteractionBlockWithClsBALViT(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 drop=0., drop_path=0., with_cffn=True, cffn_ratio=0.25, init_values=0.,
                 deform_ratio=1.0, extra_extractor=False, with_cp=False,
                 include_injector=True, include_extractor=True):
        super().__init__()

        if include_injector:
            self.injector = Injector(dim=dim, n_levels=3, num_heads=num_heads, init_values=init_values,
                                    n_points=n_points, norm_layer=norm_layer, deform_ratio=deform_ratio,
                                    with_cp=with_cp)
        else:
            self.injector = None

        if include_extractor:
            self.extractor = ExtractorBALViT(dim=dim, n_levels=1, num_heads=num_heads, n_points=n_points,
                                    norm_layer=norm_layer, deform_ratio=deform_ratio, with_cffn=with_cffn,
                                    cffn_ratio=cffn_ratio, drop=drop, drop_path=drop_path, with_cp=with_cp)
        else:
            self.extractor = None
        
        if extra_extractor:
            self.extra_injector = Injector(dim=dim, n_levels=3, num_heads=num_heads, init_values=init_values,
                        n_points=n_points, norm_layer=norm_layer, deform_ratio=deform_ratio,
                        with_cp=with_cp)
            
            self.extra_extractors = nn.Sequential(*[
                ExtractorBALViT(dim=dim, num_heads=num_heads, n_points=n_points, norm_layer=norm_layer,
                          with_cffn=with_cffn, cffn_ratio=cffn_ratio, deform_ratio=deform_ratio,
                          drop=drop, drop_path=drop_path, with_cp=with_cp)
                for _ in range(2)
            ])
        else:
            self.extra_extractors = None

    def forward(self, x, c, cls, blocks, deform_inputs1, deform_inputs2, H, W):
        if self.injector is not None:
            # cross attention
            x = torch.cat((cls, x), dim=1)

            for idx, blk in enumerate(blocks):
                # x = blk(x, H, W)
                x = blk(x)  # for RangeViT
            cls, x = x[:, :1, ], x[:, 1:, ]

        x_c = self.injector(query=x, reference_points=deform_inputs1[0],
                        feat=c, spatial_shapes=deform_inputs1[1],
                        level_start_index=deform_inputs1[2])

        if self.extractor is not None:
            # cross-attention
            c_x = self.extractor(query=c, reference_points=deform_inputs2[0],
                            feat=x, spatial_shapes=deform_inputs2[1],
                            level_start_index=deform_inputs2[2], H=H, W=W)
        if self.extra_extractors is not None:
            x_c1 = self.extra_injector(query=x_c, reference_points=deform_inputs1[0],
                    feat=c_x, spatial_shapes=deform_inputs1[1],
                    level_start_index=deform_inputs1[2])
            for extractor in self.extra_extractors:
                c_x1 = extractor(query=c_x, reference_points=deform_inputs2[0],
                                    feat=x_c, spatial_shapes=deform_inputs2[1],
                                    level_start_index=deform_inputs2[2], H=H, W=W)
                
            x_c = x_c1
            c_x = c_x1

        return x_c, c_x, cls

class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, input_dim=3, with_cp=False, 
                 stride=((2, 2), (2,1), (2,1), (1, 1)),
                 padding=(1, 1, 1, 2), dilation=(1, 1, 1, 2)):
        super().__init__()
        self.with_cp = with_cp

        self.stem = nn.Sequential(*[
            nn.Conv2d(input_dim, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SyncBatchNorm(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.SyncBatchNorm(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.SyncBatchNorm(inplanes),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=stride[0], padding=padding[0], dilation=dilation[0])
        ])
        self.conv2 = nn.Sequential(*[
            nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=1, padding=1),
            nn.SyncBatchNorm(2 * inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * inplanes, 2 * inplanes, kernel_size=3, stride=stride[1], padding=padding[1], dilation=dilation[1]),
            nn.SyncBatchNorm(2 * inplanes),
            nn.ReLU(inplace=True),
        ])
        self.conv3 = nn.Sequential(*[
            nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=1, padding=1),
            nn.SyncBatchNorm(4 * inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=stride[2], padding=padding[2], dilation=dilation[2]),
            nn.SyncBatchNorm(4 * inplanes),
            nn.ReLU(inplace=True),
        ])
        self.conv4 = nn.Sequential(*[
            nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=1, padding=2),
            nn.SyncBatchNorm(4 * inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=stride[3], padding=padding[3], dilation=dilation[3]),
            nn.SyncBatchNorm(4 * inplanes),
            nn.ReLU(inplace=True),
        ])
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x, return_bev_shapes=False):

        def _inner_forward(x):
            bev_shapes = []
            c1 = self.stem(x)
            c2 = self.conv2(c1)
            c3 = self.conv3(c2)
            c4 = self.conv4(c3)
            c4 = F.interpolate(c4, size=c3.shape[-2:], mode='bilinear', align_corners=False)

            bev_shapes.append(c2.shape[-2:])
            bev_shapes.append(c3.shape[-2:])
            bev_shapes.append(c4.shape[-2:])

            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            bs, dim, _, _ = c1.shape
            # c1 = c1.view(bs, dim, -1).transpose(1, 2)  # 4s
            c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 4s
            c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 8s
            c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 8s

            return [c1, c2, c3, c4], bev_shapes

        if self.with_cp and x.requires_grad:
            outs, bev_shapes = cp.checkpoint(_inner_forward, x)
        else:
            outs, bev_shapes = _inner_forward(x)
            
        if return_bev_shapes:
            return outs, bev_shapes
        return outs

class BALViTSpatialPriorModule(SpatialPriorModule):
    '''
    Different from the original SpatialPriorModule (SPM), this module is modified to support BALViT.

    The original SPM produces features at three scales,
        namely c2 (H//8, W//8), c3 (H//16, W//16) and c4 (H//32, W//32).
        c3 is used as the main scale while the other two scales are eventually interpolated to c3's size.

    BALViTSpatialPriorModule also produces features but at different scales,
        namely c2 (H//2, W//8), c3 (H//4, W//16) and c4 (H//8, W//32).
        c2 is used as the main scale instead.

    Implication:
    - We loss the feature at larger scale, but at least this works with RangeViT
          (the biggest scale feature is the same as ViT's scale)

    Improvement:
    - Introduce one large-scale feature
    '''

    def __init__(self, input_dim, inplanes=64, embed_dim=384, compression=(8,2), spatial_dim=(32, 64),
                 stride=((2, 2), (2,1), (2,1), (1, 1)),
                 padding=(1, 1, 1, 2), dilation=(1, 1, 1, 2)):
        super().__init__(
            inplanes=inplanes,
            embed_dim=embed_dim,
            stride=stride,
            padding=padding,
            dilation=dilation
        )

        if compression == (8,2):
            self.stem = nn.Sequential(*[
                nn.LayerNorm(normalized_shape=(input_dim, *spatial_dim)),
                nn.Conv2d(input_dim, inplanes, kernel_size=3, stride=(2, 1), padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=(2, 1), padding=1)
            ])
        elif compression == (4,4):
            self.stem = nn.Sequential(*[
                nn.LayerNorm(normalized_shape=(input_dim, *spatial_dim)),
                nn.Conv2d(input_dim, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            ])
