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

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

from .model_utils import get_grid_size_1d, get_grid_size_2d, init_weights

BatchNorm2d = nn.BatchNorm2d

class DecoderLinear(nn.Module):
    # From R. Strudel et al.
    # https://github.com/rstrudel/segmenter
    def __init__(self, n_cls, patch_size, d_encoder, patch_stride=None):
        super().__init__()

        self.d_encoder = d_encoder
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_cls = n_cls

        self.head = nn.Linear(self.d_encoder, n_cls)
        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size, skip=None):
        H, W = im_size
        GS_H, GS_W = get_grid_size_2d(H, W, self.patch_size, self.patch_stride)
        x = self.head(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=GS_H)
        return x


class UpConvBlock(nn.Module):
    def __init__(
        self,
        in_filters,
        out_filters,
        dropout_rate,
        scale_factor=(2, 8),
        drop_out=False,
        skip_filters=0):
        super(UpConvBlock, self).__init__()

        self.in_filters = in_filters
        self.out_filters = out_filters
        self.skip_filters = skip_filters

        # scale_factor has to be a tuple or a list with two elements
        if isinstance(scale_factor, int):
            scale_factor = (scale_factor, scale_factor)
        assert isinstance(scale_factor, (list, tuple))
        assert len(scale_factor) == 2
        self.scale_factor = scale_factor

        if self.scale_factor[0] != self.scale_factor[1]:
            upsample_layers = [
                nn.Conv2d(in_filters, out_filters * self.scale_factor[0] * self.scale_factor[1], kernel_size=(1, 1)),
                Rearrange('b (c s0 s1) h w -> b c (h s0) (w s1)', s0=self.scale_factor[0], s1=self.scale_factor[1]),]
        else:
            upsample_layers = [
                nn.Conv2d(in_filters, out_filters * self.scale_factor[0] * self.scale_factor[1], kernel_size=(1, 1)),
                nn.PixelShuffle(self.scale_factor[0]),]

        if drop_out:
            upsample_layers.append(nn.Dropout2d(p=dropout_rate))
        self.conv_upsample = nn.Sequential(*upsample_layers)

        self.conv1 = nn.Sequential(
            nn.Conv2d(out_filters + skip_filters, out_filters, (3, 3), padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(out_filters)
        )
        num_filters = out_filters
        output_layers = [
            nn.Conv2d(num_filters, out_filters, kernel_size=(1, 1)),
            nn.LeakyReLU(),
            nn.BatchNorm2d(out_filters),
        ]
        if drop_out:
            output_layers.append(nn.Dropout2d(p=dropout_rate))
        self.conv_output = nn.Sequential(*output_layers)

    def forward(self, x, skip=None):
        x_up = self.conv_upsample(x) # increase spatial size by a scale factor. B, 2*base_channels, image_size[0], image_size[1]

        if self.skip_filters > 0:
            assert skip is not None
            assert skip.shape[1] == self.skip_filters
            x_up = torch.cat((x_up, skip), dim=1)

        x_up_out = self.conv_output(self.conv1(x_up))
        return x_up_out


class DecoderUpConv(nn.Module):
    def __init__(
        self,
        n_cls,
        patch_size,
        d_encoder,
        d_decoder,
        scale_factor=(2, 8),
        patch_stride=None,
        dropout_rate=0.2,
        drop_out=False,
        skip_filters=0):
        super().__init__()

        self.d_encoder = d_encoder
        self.d_decoder = d_decoder
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_cls = n_cls

        self.up_conv_block = UpConvBlock(
            d_encoder, d_decoder,
            dropout_rate=dropout_rate,
            scale_factor=scale_factor,
            drop_out=drop_out,
            skip_filters=skip_filters)

        self.head = nn.Conv2d(d_decoder, n_cls, kernel_size=(1, 1))
        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size, skip=None, return_features=False):
        H, W = im_size
        GS_H, GS_W = get_grid_size_2d(H, W, self.patch_size, self.patch_stride)
        x = rearrange(x, 'b (h w) c -> b c h w', h=GS_H) # B, d_model, image_size[0]/patch_stride[0], image_size[1]/patch_stride[1]
        x = self.up_conv_block(x, skip)
        if return_features:
            return x
        else:
            return self.head(x)        

class DecoderProgressiveLight(nn.Module):
    def __init__(
        self,
        n_cls,
        patch_size,
        d_encoder,
        d_decoder,
        scale_factor=(2, 8),
        patch_stride=None,
        dropout_rate=0.2,
        drop_out=False,
        num_decoder_layers=4,
        num_aux_heads = 1,
        skip_filters=0):
        super().__init__()

        # Not using scale factor for now. The decoder works only for a fixed scale factor of 2, 8 of rangeview decoder.
        assert scale_factor[0] == 2 and scale_factor[1] == 8, "Only scale factor of (2, 8) of rangeview decoder is supported"
        self.d_encoder = d_encoder
        self.d_decoder = d_decoder
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_cls = n_cls
        self.decoder_convs = nn.ModuleList()
        self.skip_filters = skip_filters

        self.up_conv_block1 = UpConvBlock(
            d_encoder, d_decoder,
            dropout_rate=dropout_rate,
            scale_factor=(2, 1),
            drop_out=drop_out,
            skip_filters=d_encoder)
    
        self.up_conv_block2 = UpConvBlock(
            d_decoder, d_decoder,
            dropout_rate=dropout_rate,
            scale_factor=(2, 1),
            drop_out=drop_out,
            skip_filters=d_encoder)


        self.up_conv_block = UpConvBlock(
            d_decoder, d_decoder,
            dropout_rate=dropout_rate,
            scale_factor=(2, 2),
            drop_out=drop_out,
            skip_filters=0)


        self.aux_heads = nn.ModuleList()
        for i in range(num_aux_heads):
            self.aux_heads.append(
                nn.Conv2d(d_decoder, n_cls*32, kernel_size=(1, 1))
                )     

        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size, skip=None, return_features=False):
        x[0] = F.interpolate(x[0], size=(x[1].shape[2], x[1].shape[3]), mode='bilinear', align_corners=False)
        x_i = x[0] + x[1]    
        x_i = self.up_conv_block1(x_i, x[2])
        x_auxs = []
        if len(self.aux_heads) >2:
            x_auxs.append(self.aux_heads[2](F.interpolate(x_i, size=im_size, mode='bilinear', align_corners=False)))

            
        x_i = self.up_conv_block2(x_i, x[3])
        if len(self.aux_heads) >=2:
           x_auxs.append(self.aux_heads[1](F.interpolate(x_i, size=im_size, mode='bilinear', align_corners=False)))
        
        x_i = self.up_conv_block(x_i)

        if len(self.aux_heads) >=1:
            x = F.interpolate(x_i, size=im_size, mode='bilinear', align_corners=False)
            x = self.aux_heads[0](x)
            x = x.permute(0,2,3,1)
            new_shape = list(x.size())[:3] + [32,self.n_cls]
            x = x.view(new_shape)
            x = x.permute(0,4,1,2,3)
            x_auxs.append(x)
            
        return x_auxs     
    
class DecoderProgressive(nn.Module):
    def __init__(
        self,
        n_cls,
        patch_size,
        d_encoder,
        d_decoder,
        scale_factor=(2, 8),
        patch_stride=None,
        dropout_rate=0.2,
        drop_out=False,
        num_decoder_layers=4,
        num_aux_heads = 3,
        skip_filters=0):
        super().__init__()

        self.d_encoder = d_encoder
        self.d_decoder = d_decoder
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_cls = n_cls
        self.decoder_convs = nn.ModuleList()
        self.skip_filters = skip_filters

        for i in range(num_decoder_layers):
            layers = nn.Sequential(
                nn.Conv2d(d_encoder, 2 * d_decoder, kernel_size=(1, 1)),
                DepthwiseSeparableConv2d(
                   2 * d_decoder,
                    2 * d_decoder,
                    kernel_size=5,
                    padding=2,
                    norm1="BN",
                    activation1=F.relu,
                    norm2="BN",
                    activation2=F.relu,
                ),
                DepthwiseSeparableConv2d(
                    2 * d_decoder,
                    d_decoder,
                    kernel_size=5,
                    padding=2,
                    norm1="BN",
                    activation1=F.relu,
                    norm2="BN",
                    activation2=F.relu,
                )
            )
            self.decoder_convs.append(layers)
            
        self.additional_filters = nn.ModuleList()
        for i in range(num_decoder_layers - 1):
            self.additional_filters.append(
                                Conv2d(
                                d_decoder,
                                d_decoder,
                                kernel_size=(3, 3),
                                padding=1,
                                stride=1,
                                norm=get_norm("BN", d_decoder),
                                activation=F.relu,
        ))
            
        out_filters = d_decoder  
        in_filters = num_decoder_layers * d_decoder 
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_filters, out_filters, (3, 3), padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(out_filters)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_filters + skip_filters, out_filters, (3, 3), padding=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(out_filters)
        )
        num_filters = out_filters
        self.aux_heads = nn.ModuleList()
        for i in range(num_aux_heads):
            self.aux_heads.append(
                nn.Sequential(
                nn.Conv2d(out_filters, out_filters, (5, 5), padding=2),
                nn.LeakyReLU(),
                nn.BatchNorm2d(out_filters),                 
                nn.Conv2d(d_decoder, n_cls, kernel_size=(1, 1))
                ))     
        self.head = nn.Conv2d(d_decoder, n_cls, kernel_size=(1, 1))    
        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size, skip=None, return_features=False):
        H, W = im_size
        GS_H, GS_W = get_grid_size_2d(H, W, self.patch_size, self.patch_stride)
        
        xs, x_auxs = [], []

        # Process decoder outputs
        for i, x_i in enumerate(x):
            x_i = self.decoder_convs[i](x_i)

            if i == 0 and len(self.aux_heads) > 2:
                x_auxs.append(self.aux_heads[2](F.interpolate(x_i, size=(H, W), mode='bilinear', align_corners=False)))

            x_i = F.interpolate(x_i, size=(H, W // 2), mode='bilinear', align_corners=False)

            if xs:  # Add previous output if not first layer
                x_i += xs[-1]

            if i < len(self.decoder_convs) - 1:
                x_i = self.additional_filters[i](x_i)

            xs.append(x_i)
            
        # Process final auxiliary head
        if len(self.aux_heads) >= 2:
            x_auxs.append(self.aux_heads[1](F.interpolate(xs[-1], size=(H, W), mode='bilinear', align_corners=False)))

        # Concatenate and process final output
        x = torch.cat(xs, dim=1)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        x = self.conv1(x)
        
        if self.skip_filters > 0 and skip is not None:
            x = torch.cat((x, skip), dim=1)

        x = self.conv2(x)

        if len(self.aux_heads) >=1:
            x_auxs.append(self.aux_heads[0](x)) 

        return x_auxs
        
    def break_down_dimension(self, scale):
        """
        Break down a single dimension scale (assumed in {1,2,4,8})
        into three factors, each either 1 or 2, so that their product
        equals 'scale'.
        
        Examples:
        scale=1 -> [1, 1, 1]
        scale=2 -> [2, 1, 1]
        scale=4 -> [2, 2, 1]
        scale=8 -> [2, 2, 2]
        """
        factors = [1, 1, 1]
        # We repeatedly divide the scale by 2 (up to 3 times),
        # assigning factor=2 each time, until we've reached 1.
        i = 0
        current = scale
        while current > 1 and i < 3:
            factors[i] = 2
            current //= 2  # assuming scale is a power of 2
            i += 1
        return factors

    def generate_scales(self, scale_factor):
        """
        Given a 2D scale_factor (height_scale, width_scale),
        return a list of 3 scale pairs whose product matches
        the final scale_factor across each dimension.
        
        For example:
        (2, 8) -> [(2, 2), (1, 2), (1, 2)]
        (1, 8) -> [(1, 2), (1, 2), (1, 2)]
        (4, 8) -> [(2, 2), (2, 2), (1, 2)]
        """
        h_scale, w_scale = scale_factor
        
        # Break each dimension into three steps of 1 or 2
        h_factors = self.break_down_dimension(h_scale)  # e.g. [2,1,1] if h_scale=2
        w_factors = self.break_down_dimension(w_scale)  # e.g. [2,2,2] if w_scale=8
        
        # Combine them step by step
        scales = [(h_factors[i], w_factors[i]) for i in range(3)]
        return scales
        
class DepthwiseSeparableConv2d(nn.Module):
    """
    A kxk depthwise convolution + a 1x1 convolution.

    In :paper:`xception`, norm & activation are applied on the second conv.
    :paper:`mobilenet` uses norm & activation on both convs.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        dilation=1,
        stride=1,
        *,
        norm1=None,
        activation1=None,
        norm2=None,
        activation2=None,
    ):
        """
        Args:
            norm1, norm2 (str or callable): normalization for the two conv layers.
            activation1, activation2 (callable(Tensor) -> Tensor): activation
                function for the two conv layers.
        """
        super().__init__()
        self.depthwise = Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            stride=stride,
            bias=not norm1,
            norm=get_norm(norm1, in_channels),
            activation=activation1,
        )
        self.pointwise = Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=not norm2,
            norm=get_norm(norm2, out_channels),
            activation=activation2,
        )

        # default initialization
        c2_msra_fill(self.depthwise)
        c2_msra_fill(self.pointwise)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))
    
class Conv2d(nn.Conv2d):
    """
    A wrapper around :class:`torch.nn.Conv2d` to support empty inputs and more features.
    """

    def __init__(self, *args, **kwargs):
        """
        Extra keyword arguments supported in addition to those in `torch.nn.Conv2d`:

        Args:
            norm (nn.Module, optional): a normalization layer
            activation (callable(Tensor) -> Tensor): a callable activation function

        It assumes that norm layer is used before activation.
        """
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)

        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = F.conv2d(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x
    
def get_norm(norm, out_channels):
    """
    Args:
        norm (str or callable): either one of BN, SyncBN, FrozenBN, GN;
            or a callable that takes a channel number and returns
            the normalization layer as a nn.Module.

    Returns:
        nn.Module or None: the normalization layer
    """
    if norm is None:
        return None
    if isinstance(norm, str):
        if len(norm) == 0:
            return None
        norm = {
            "BN": BatchNorm2d,
        }[norm]
    return norm(out_channels)

def c2_msra_fill(module: nn.Module) -> None:
    """
    Initialize `module.weight` using the "MSRAFill" implemented in Caffe2.
    Also initializes `module.bias` to 0.

    Args:
        module (torch.nn.Module): module to initialize.
    """
    # pyre-fixme[6]: For 1st argument expected `Tensor` but got `Union[Module, Tensor]`.
    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
    if module.bias is not None:
        # pyre-fixme[6]: For 1st argument expected `Tensor` but got `Union[Module,
        #  Tensor]`.
        nn.init.constant_(module.bias, 0)