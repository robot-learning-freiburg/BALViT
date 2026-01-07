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

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoders import DecoderProgressiveLight
from .kpconv.blocks import KPConv
from .model_utils import padding, unpadding


def resample_grid(predictions, py, px):
    pypx = torch.stack([px, py], dim=3)
    resampled = F.grid_sample(predictions, pypx)
    return resampled


import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


class KPClassifier(nn.Module):
    # Adapted from D. Kochanov et al.
    # https://github.com/DeyvidKochanov-TomTom/kprnet
    def __init__(self, in_channels=256, out_channels=256, num_classes=17, dummy=False):
        super(KPClassifier, self).__init__()
        self.kpconv = KPConv(
            kernel_size=15,
            p_dim=3,
            in_channels=in_channels,
            out_channels=out_channels,
            KP_extent=1.2,
            radius=0.60,
        )
        self.dummy = dummy
        if self.dummy:
            del self.kpconv
            self.kpconv = nn.Linear(in_channels, out_channels)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.head = nn.Conv2d(out_channels, num_classes, 1)

        self.head2d = nn.Conv2d(out_channels, num_classes, 1)
        self.bn2d = nn.BatchNorm2d(out_channels)
        

    def forward(self, x, px, py, pxyz, pknn, num_points):
        assert px.shape[0] == py.shape[0]
        assert px.shape[0] == pxyz.shape[0]
        assert px.shape[0] == pknn.shape[0]
        assert px.shape[0] == num_points.sum().item()
        res = []
        offset = 0
        batch_size = x.shape[0]
        mask2d = self.head2d(self.relu(self.bn2d(x)))
        for i in range(batch_size):
            len = num_points[i]
            px_i = px[offset:(offset+len)].unsqueeze(0).unsqueeze(1).contiguous()
            py_i = py[offset:(offset+len)].unsqueeze(0).unsqueeze(1).contiguous()
            points = pxyz[offset:(offset+len)].contiguous()
            pknn_i = pknn[offset:(offset+len)].contiguous()
            resampled = F.grid_sample(
                x[i].unsqueeze(0), torch.stack([px_i, py_i], dim=3),
                align_corners=False, padding_mode='border')
            feats = resampled.squeeze().t()

            if feats.shape[0] != points.shape[0]:
                print(f'feats.shape={feats.shape} vs points.shape={points.shape}')
            assert feats.shape[0] == points.shape[0]
            if self.dummy:
                feats = self.kpconv(feats)
            else:
                feats = self.kpconv(points, points, pknn_i, feats)
            res.append(feats)
            offset += len

        assert offset == px.shape[0]
        res = torch.cat(res, axis=0).unsqueeze(2).unsqueeze(3)
        res = self.relu(self.bn(res))
        return self.head(res), mask2d

    def post_filter_predictions(
        self,
        coords: np.ndarray,
        labels: np.ndarray,
        radius: float = 0.5,
        min_component_size: int = 20
    ):
        """
        Post-process predictions using majority-vote smoothing + connected-component filtering.
        
        Args:
            coords (np.ndarray): (N, 3) array of point coordinates
            labels (np.ndarray): (N,) array of predicted labels
            radius (float): search radius for local neighbors
            min_component_size (int): minimum component size to keep a label cluster

        Returns:
            np.ndarray: (N,) array of refined labels
        """
        # ----- 1) Majority-Vote Smoothing -----
        # Build neighbor graph for all points
        # Depending on your data size, radius-based or kNN-based might be more efficient.
        nbrs = NearestNeighbors(radius=radius).fit(coords)
        # For each point, find neighbors within 'radius'
        # The result is a list of arrays (one array of indices per point)
        neighbor_indices = nbrs.radius_neighbors(coords, return_distance=False)
        
        smoothed_labels = labels.copy()
        for i in range(coords.shape[0]):
            # gather the labels of neighbors
            neighbor_lbls = labels[neighbor_indices[i]]
            # pick the most frequent label among neighbors
            most_common_label = np.bincount(neighbor_lbls).argmax()
            smoothed_labels[i] = most_common_label

        # ----- 2) Connected-Component Filtering -----
        # BFS/DFS to find connected components per label
        final_labels = smoothed_labels.copy()

        visited = np.zeros_like(final_labels, dtype=bool)
        
        # adjacency via neighbor_indices
        def get_neighbors(idx):
            """Return all neighbor indices that share the same label as idx."""
            return neighbor_indices[idx][smoothed_labels[neighbor_indices[idx]] == smoothed_labels[idx]]

        for i in range(len(final_labels)):
            if visited[i]:
                continue
            
            # BFS (or DFS) to collect all connected points of the same label
            comp_label = final_labels[i]
            queue = [i]
            connected_component = []
            
            while queue:
                current = queue.pop()
                if visited[current]:
                    continue
                visited[current] = True
                connected_component.append(current)
                
                # get neighbors with the same label
                neighs = get_neighbors(current)
                for n in neighs:
                    if not visited[n]:
                        queue.append(n)
            
            # Now we have all points in this connected component
            comp_size = len(connected_component)
            
            # If it's smaller than threshold, re-label or mark them as outliers
            if comp_size < min_component_size:
                # A common approach is to set a special "ignore" label. Example = -1.
                # Or you can find the nearest bigger cluster label for them.
                for idx in connected_component:
                    final_labels[idx] = 3 # Example outlier/ignore label

        return final_labels

class BALViT_KPConv(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
        kpclassifier,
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
        del self.decoder.head
        self.kpclassifier = kpclassifier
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

    def forward_2d_features(self, im, args=None, intermediate_features=False, pretrain=False):
        H_ori, W_ori = im.size(2), im.size(3)
        im = padding(im, self.patch_size)
        H, W = im.size(2), im.size(3)

        if args is not None:
            x, skip, patch_embed = self.encoder(im, return_features=intermediate_features) # x.shape = [16, 577, 384]
        else:
            x, skip, patch_embed = self.encoder(im, args, return_features=intermediate_features)

        if pretrain:
            return x, patch_embed
        
        # remove CLS tokens for decoding
        num_extra_tokens = 1
        x = x[:, num_extra_tokens:] # x.shape = [16, 576, 384]
        
        feats = self.decoder(x, (H, W), skip, return_features=True)
        feats = F.interpolate(feats, size=(H, W), mode='bilinear', align_corners=False)
        feats = unpadding(feats, (H_ori, W_ori))

        if intermediate_features:
            return feats, patch_embed
        return feats

    def forward(self, im, px=None, py=None, pxyz=None, pknn=None, num_points=None, intermediate_features=False, pretrain=False):
        # interpolate to H
        if self.interpolate_h_to and self.interpolate_w_to:
            im = F.interpolate(im, size=(self.interpolate_h_to, self.interpolate_w_to), mode="bilinear", align_corners=False)
        elif self.interpolate_h_to:
            im = F.interpolate(im, size=(self.interpolate_h_to, im.shape[-1]), mode="bilinear", align_corners=False)
        elif self.interpolate_w_to:
            im = F.interpolate(im, size=(im.shape[-2], self.interpolate_w_to), mode="bilinear", align_corners=False)

        if intermediate_features:
            feats, patch_embed = self.forward_2d_features(im, args=[], intermediate_features=intermediate_features, pretrain=pretrain)
            if pretrain:
                return feats, patch_embed
        else:
            feats = self.forward_2d_features(im, pretrain=pretrain)

        masks3d, mask2d = self.kpclassifier(feats, px, py, pxyz, pknn, num_points)

        if intermediate_features:
            return masks3d, mask2d, patch_embed
        return masks3d, mask2d


class RangeBevViT(BALViT_KPConv):
    def __init__(
                self,
                encoder,
                decoder,
                bev_decoder,
                kpclassifier,
                n_cls,
                interpolate_h_to = None
    ):
        super(RangeBevViT, self).__init__(encoder, decoder, kpclassifier, n_cls, interpolate_h_to)
        
        self.decoder_bev = bev_decoder
        self.decoder_bev = DecoderProgressiveLight(n_cls,
                            None,
                            384,
                            128,
                            scale_factor=(2, 8),
                            patch_stride=None,
                            dropout_rate=0.2,
                            drop_out=False,
                            num_decoder_layers=4,
                            num_aux_heads = 1,
                            skip_filters=384)

    def forward_2d_features(self, rv,  px, py, pxyz, polar_xyz=None, polar_xyz_org=None, polar_grid_ind=None, no_points=None, intermediate_features=False):
        rv_H_ori, rv_W_ori = rv.size(2), rv.size(3)
        rv = padding(rv, self.patch_size)
        rv_H, rv_W = rv.size(2), rv.size(3)

        x, c, skip, patch_embed, bev_size = self.encoder(rv,  px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points)

        feats = self.decoder(x, (rv_H, rv_W), skip, return_features=True)
        bev_feats = self.decoder_bev(c, (bev_size[0], bev_size[1]), None, return_features=True)
        feats= F.interpolate(feats, size=(rv_H_ori, rv_W_ori), mode='bilinear', align_corners=False)
        feats = unpadding(feats, (rv_H_ori, rv_W_ori))
        
        if intermediate_features:
                return feats, patch_embed, bev_feats
        return feats, bev_feats


    def forward(self, im, px, py, pxyz, pknn, num_points, polar_xyz, polar_grid_ind, no_points, polar_xyz_org=None, intermediate_features=False):
        bev_feats = None
        if intermediate_features:
            feats, patch_embed, bev_feats = self.forward_2d_features(im, px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points, intermediate_features=intermediate_features)
        else:
            feats, bev_feats = self.forward_2d_features(im, px, py, pxyz, polar_xyz, polar_xyz_org, polar_grid_ind, no_points)

        if bev_feats is not None and intermediate_features:
            maskbev = bev_feats 
          
        masks3d, mask2d = self.kpclassifier(feats, px, py, pxyz, pknn, num_points)

        if intermediate_features:
            return masks3d, maskbev, patch_embed
        return masks3d, mask2d, bev_feats