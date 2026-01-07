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

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_utils import adapt_input_conv, resize_pos_embed


class BALViT(nn.Module):
    def __init__(
            self,
            balvit_internal: nn.Module,
            backbone: str,
            pretrained_path=None,
            reuse_pos_emb=False,
            reuse_patch_emb=False,
            reuse_conv_stem=False,
            kd_conv_stem=False,
            pretrained_path_bev=None
    ):
        super(BALViT, self).__init__()

        # Create BALViT model
        self.balvit = balvit_internal

        old_state_dict = self.balvit.state_dict()

        # Loading pre-trained weights in the ViT encoder
        if pretrained_path is not None:
            print(f'Loading pretrained parameters from {pretrained_path}')
            if pretrained_path == 'timmImageNet21k':
                vit_imagenet = timm.create_model(backbone, pretrained=True) #.cuda()
                pretrained_state_dict = vit_imagenet.state_dict() # nb keys: 152
                all_keys = list(pretrained_state_dict.keys())
                for key in all_keys:
                    pretrained_state_dict['encoder.'+key] = pretrained_state_dict.pop(key)
                print(pretrained_state_dict.keys())
            else:
                pretrained_state_dict = torch.load(pretrained_path, map_location='cpu')
                if 'model' in pretrained_state_dict:
                    pretrained_state_dict = pretrained_state_dict['model']
                pretrained_state_dict = {k.removeprefix("pretrained.") if k.startswith("pretrained.") else k: v for k, v in pretrained_state_dict.items()}
                # elif 'pos_embed' in pretrained_state_dict.keys():
                #     all_keys = list(pretrained_state_dict.keys())
                #     for key in all_keys:
                #         pretrained_state_dict['encoder.'+key] = pretrained_state_dict.pop(key)

                if not str(list(pretrained_state_dict.keys())[0]).startswith("encoder."):
                    all_keys = list(pretrained_state_dict.keys())
                    for key in all_keys:
                        pretrained_state_dict['encoder.' + key] = pretrained_state_dict.pop(key)

            if reuse_conv_stem:
                print("Reusing convolutional stem.")
                for key in old_state_dict.keys():
                    if not key.startswith('encoder'):
                        continue
                    assert old_state_dict[key].shape == pretrained_state_dict[key].shape
                    old_state_dict[key] = pretrained_state_dict[key]

            else:
                # Reuse pre-trained positional embeddings
                if reuse_pos_emb:
                    # Resize the existing position embeddings to the desired size
                    print('Reusing positional embeddings.')
                    image_size = self.balvit.encoder.image_size
                    patch_size = self.balvit.encoder.patch_size
                    patch_stride = self.balvit.encoder.patch_stride
                    gs_new_h = int((image_size[0] - patch_size[0]) // patch_stride[0] + 1)
                    gs_new_w = int((image_size[1] - patch_size[1]) // patch_stride[1] + 1)
                    num_extra_tokens = 1
                    resized_pos_emb = resize_pos_embed(pretrained_state_dict['encoder.pos_embed'],
                                                    grid_old_shape=None,
                                                    grid_new_shape=(gs_new_h, gs_new_w),
                                                    num_extra_tokens=num_extra_tokens)
                    pretrained_state_dict['encoder.pos_embed'] = resized_pos_emb
                else:
                    del pretrained_state_dict['encoder.pos_embed'] # remove positional embeddings

                # Reuse pre-trained patch embeddings
                if reuse_patch_emb:
                    assert self.balvit.encoder.conv_stem == 'none' # no patch embedding if a convolutional stem is used
                    print('Reusing patch embeddings.')

                    assert (old_state_dict['encoder.patch_embed.proj.bias'].shape
                            == pretrained_state_dict['encoder.patch_embed.proj.bias'].shape)
                    old_state_dict['encoder.patch_embed.proj.bias'] = pretrained_state_dict['encoder.patch_embed.proj.bias']
                    _, _, gs_new_h, gs_new_w = old_state_dict['encoder.patch_embed.proj.weight'].shape

                    reshaped_weight = adapt_input_conv(
                        self.balvit.encoder.channels,
                        pretrained_state_dict['encoder.patch_embed.proj.weight']
                    )
                    reshaped_weight = F.interpolate(reshaped_weight, size=(gs_new_h, gs_new_w), mode='bilinear') # I think this needs to be patch_size
                    pretrained_state_dict['encoder.patch_embed.proj.weight'] = reshaped_weight
                elif kd_conv_stem:
                    assert (old_state_dict['encoder.patch_embed_frozen.proj.bias'].shape
                            == pretrained_state_dict['encoder.patch_embed.proj.bias'].shape)

                    pretrained_state_dict['encoder.patch_embed_frozen.proj.bias'] = pretrained_state_dict.pop('encoder.patch_embed.proj.bias')
                    # reshaped_weight = F.interpolate(, size=(patch_size), mode='bilinear')
                    pretrained_state_dict['encoder.patch_embed_frozen.proj.weight'] = pretrained_state_dict.pop('encoder.patch_embed.proj.weight')
                    print('Renaming patch embedding for frozen part!')
                else:
                    del pretrained_state_dict['encoder.patch_embed.proj.weight']    # remove patch embedding layers
                    del pretrained_state_dict['encoder.patch_embed.proj.bias']      # remove patch embedding layers
            
            # Delete the pre-trained weights of the decoder
            decoder_keys = []
            for key in pretrained_state_dict.keys():
                if 'decoder' in key:
                    decoder_keys.append(key)
            for decoder_key in decoder_keys:
                del pretrained_state_dict[decoder_key]
        else:
            pretrained_state_dict = {}
                
        if pretrained_path_bev is not None:
            pretrained_state_dict_bev = torch.load(pretrained_path_bev, map_location='cpu', weights_only=True)

            all_keys_pp = [x for x in list(pretrained_state_dict_bev.keys()) if 'PPmodel' in x]
            for key in all_keys_pp:
                new_key_name = key.replace('PPmodel', 'encoder.bev_pointnet.pointnet')
                pretrained_state_dict[new_key_name] = pretrained_state_dict_bev.pop(key)
                    

        if pretrained_path is not None or pretrained_path_bev is not None:
            msg = self.balvit.load_state_dict(pretrained_state_dict, strict=False)
            print(f'{msg}')

    def counter_model_parameters(self):
        stats = {}
        stats['total_num_parameters'] = count_parameters(self.balvit)
        stats['decoder_num_parameters'] = count_parameters(self.balvit.decoder)
        stats['stem_num_parameters'] = count_parameters(self.balvit.encoder.patch_embed)
        stats['encoder_num_parameters'] = count_parameters(self.balvit.encoder) - stats['stem_num_parameters']
        return stats

    def forward(self, args):
        return self.balvit(**args)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    model = BALViT(
                     backbone='vit_small_patch14_384',
                     decoder='linear',
                     image_size=(32, 384),
                     pretrained_path=None,
                     reuse_pos_emb=True)
