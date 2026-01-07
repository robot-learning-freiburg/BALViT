import torch
from torch import nn
from timm.layers import trunc_normal_
import torch.nn.functional as F

from .blocks import Block
from .stems import PatchEmbedding, ConvStem, ConvStemModified
from .model_utils import init_weights, resize_pos_embed


class VisionTransformer(nn.Module):
    def __init__(
            self,
            image_size,
            patch_size,
            n_layers,
            d_model,
            d_ff,
            n_heads,
            n_cls,
            dropout=0.1,
            drop_path_rate=0.0,
            channels=3,
            init_values_b=None,
            patch_stride=None,
            conv_stem='none',
            stem_base_channels=32,
            stem_hidden_dim=None,
            freeze_stem=False,
            dinov2_stem=False,
            num_resnet_blocks = 4,
            *args, **kwargs
    ):
        super().__init__()

        self.conv_stem = conv_stem
        self.drop_path_rate = drop_path_rate

        if self.conv_stem == 'none':
            self.patch_embed = PatchEmbedding(
                image_size,
                patch_size,
                patch_stride,
                d_model,
                channels,)
        elif self.conv_stem == 'ConvStem':
            assert patch_stride == patch_size # patch_size = patch_stride if a convolutional stem is used
            self.patch_embed = ConvStem(
                in_channels=channels,
                base_channels=stem_base_channels,
                img_size=image_size,
                patch_stride=patch_stride,
                embed_dim=d_model,
                flatten=True,
                hidden_dim=stem_hidden_dim,
                num_resnet_blocks=num_resnet_blocks)

        elif self.conv_stem == 'ConvStemModified':
            assert patch_stride == patch_size # patch_size = patch_stride if a convolutional stem is used
            self.patch_embed = ConvStemModified(
                in_channels=channels,
                base_channels=stem_base_channels,
                img_size=image_size,
                patch_stride=patch_stride,
                embed_dim=d_model,
                flatten=True,
                hidden_dim=stem_hidden_dim)

        elif self.conv_stem == 'KDConvStem':
            if dinov2_stem:
                self.patch_embed_frozen = PatchEmbedding(
                (70, 392),
                (14, 14),
                None,
                d_model,
                3,)
            else:
                self.patch_embed_frozen = PatchEmbedding(
                image_size,
                (16, 16),
                None,
                d_model,
                3,)
                self.pos_embed_frozen = nn.Parameter(
                torch.randn(1, 96 + 1, d_model))

            self.patch_embed = ConvStemModified(
                in_channels=channels,
                base_channels=stem_base_channels,
                img_size=image_size,
                patch_stride=patch_stride,
                embed_dim=d_model,
                flatten=True,
                hidden_dim=stem_hidden_dim)

        self.channels = channels
        self.patch_size = patch_size
        self.PS_H, self.PS_W = patch_size
        self.patch_stride = patch_stride
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)
        self.n_cls = n_cls
        self.image_size = image_size

        # cls and pos tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.patch_embed.num_patches + 1, d_model))

        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, n_layers)]
        self.blocks = nn.ModuleList(
                [Block(d_model, n_heads, d_ff, dropout, dpr[i], init_values_b=init_values_b) for i in range(n_layers)]
            )

        self.norm = nn.LayerNorm(d_model)

        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)

        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_grid_size(self, H, W):
        return self.patch_embed.get_grid_size(H, W)

    def forward(self, im, args=None, return_features=False):
        x, skip, patch_embed = self.get_input_embeddings(im)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        if return_features:
            return x, skip, patch_embed

        return x, skip, None  # x.shape = [16, 577, 384]
    
    def get_input_embeddings(self, im):
        # get input embeddings
        B, _, H, W = im.shape
        trainable_x, skip = self.patch_embed(im)  # x.shape = (batch, num_patches, embed_dim)
        # add cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, trainable_x), dim=1)  # x.shape = (batch, 1 + num_patches, embed_dim)

        # add positional embedding
        pos_embed = self.pos_embed
        num_extra_tokens = 1
        if x.shape[1] != self.pos_embed.shape[1]:
            grid_H, grid_W = self.get_grid_size(H, W)
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (grid_H, grid_W),
                num_extra_tokens
            )
        x = x + pos_embed
        # dropout
        x = self.dropout(x)

        if self.conv_stem == 'KDConvStem':
            with torch.no_grad():
                linear_stem_x, _ = self.patch_embed_frozen(im)
            return x, skip, (trainable_x, linear_stem_x)

        return x, skip, None

    def get_input_embeddings_with_xyzpos(self, im, pos):
        # get input embeddings
        B, _, H, W = im.shape
        trainable_x, skip = self.patch_embed(im,pos)  # x.shape = (batch, num_patches, embed_dim)

        # add cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, trainable_x), dim=1)  # x.shape = (batch, 1 + num_patches, embed_dim)

        # add positional embedding
        pos_embed = self.pos_embed
        num_extra_tokens = 1
        if x.shape[1] != self.pos_embed.shape[1]:
            grid_H, grid_W = self.get_grid_size(H, W)
            pos_embed = resize_pos_embed(
                pos_embed,
                self.patch_embed.grid_size,
                (grid_H, grid_W),
                num_extra_tokens
            )
        x = x + pos_embed

        # dropout
        x = self.dropout(x)

        if self.conv_stem == 'KDConvStem':
            with torch.no_grad():
                linear_stem_x, _ = self.patch_embed_frozen(im)
            return x, skip, (trainable_x, linear_stem_x)

        return x, skip, None