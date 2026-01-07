from torch import nn
import torch
import numpy as np
import scipy
from kornia.enhance import image_histogram2d, histogram2d, histogram


class KD_CKA_Loss(nn.Module):
    def __init__(self, sim_type=None, bev_kd=False, weighting=0.05):
        super(KD_CKA_Loss, self).__init__()
        self.weighting = weighting
        self.initial_weighting = weighting
        self.device = None
        self.decay_steps = 200
        self.bev_kd = bev_kd

    def forward(self, patch_embed):
        if self.bev_kd:
            if patch_embed[0] is not None:
                conv, linear = patch_embed[0][0], patch_embed[0][1]
            bev, _ = patch_embed[1], patch_embed[2]
            loss_bev = 1 - self.linear_CKA(bev, linear)
        else:
            conv, linear = patch_embed[0][0], patch_embed[0][1]
        self.device = conv.device
        loss = 1 - torch.clamp(self.linear_CKA(conv, linear), min=0, max=1)
        if self.bev_kd:
            loss = loss + loss_bev
        return loss * self.weighting

    # adapted from https://github.com/jayroxis/CKA-similarity/blob/main/CKA.py

    def linear_CKA(self, X, Y):
        L_X = self.centering(torch.matmul(X.permute(0, 2, 1), X))
        L_Y = self.centering(torch.matmul(Y.permute(0, 2, 1), Y))
        hsic = self.linear_HSIC(L_X, L_Y)
        var1 = torch.sqrt(self.linear_HSIC(L_X, L_X))
        var2 = torch.sqrt(self.linear_HSIC(L_Y, L_Y))
        return hsic / (var1 * var2)

    def linear_HSIC(self, L_X, L_Y):
        return torch.sum(L_X * L_Y)

    def centering(self, K):
        n = K.shape[1]
        unit = torch.ones([n, n], device=self.device)
        I = torch.eye(n, device=self.device)
        H = I - unit / n
        return torch.matmul(torch.matmul(H, K), H)

    def update_weights(self, epoch, max_epoch):
        if epoch > self.decay_steps:
            self.weighting = 0
        else:
            self.weighting = (self.initial_weighting * (1 - epoch / self.decay_steps) ** 0.5)


class KD_CKA_UC_Loss(nn.Module):
    def __init__(self, sim_type=None, weighting=0.05):
        super(KD_CKA_UC_Loss, self).__init__()
        self.weighting = weighting
        self.initial_weighting = weighting
        self.device = None
        self.decay_steps = 40

    def forward(self, patch_embed):
        conv, linear = patch_embed[0], patch_embed[1]
        self.device = conv.device
        loss = self.linear_CKA(conv, linear)
        return loss * self.weighting

    # adapted from https://github.com/jayroxis/CKA-similarity/blob/main/CKA.py
    def linear_CKA(self, X, Y):
        hsic = self.linear_HSIC(X, Y)
        var1 = torch.sqrt(self.linear_HSIC(X, X))
        var2 = torch.sqrt(self.linear_HSIC(Y, Y))
        return hsic / (var1 * var2)

    def linear_HSIC(self, X, Y):
        L_X = torch.matmul(X.permute(0, 2, 1), X)
        L_Y = torch.matmul(Y.permute(0, 2, 1), Y)
        return torch.sum(L_X * L_Y)

    def update_weights(self, epoch, max_epoch):
        if epoch > self.decay_steps:
            self.weighting = 0
        else:
            self.weighting = (self.initial_weighting * (1 - epoch / self.decay_steps) ** 0.5)
