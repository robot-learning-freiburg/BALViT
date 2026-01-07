'''
From Z. Zhuang et al.
https://github.com/ICEORY/PMF
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalSoftmaxLoss(nn.Module):
    def __init__(self, n_classes, gamma=1, alpha=0.8, softmax=True):
        super(FocalSoftmaxLoss, self).__init__()
        self.gamma = gamma
        self.n_classes = n_classes

        if isinstance(alpha, list):
            assert len(alpha) == n_classes, 'len(alpha)!=n_classes: {} vs. {}'.format(
                len(alpha), n_classes)
            self.alpha = torch.Tensor(alpha)
        elif isinstance(alpha, np.ndarray):
            assert alpha.shape[0] == n_classes, 'len(alpha)!=n_classes: {} vs. {}'.format(
                len(alpha), n_classes)
            self.alpha = torch.from_numpy(alpha)
        else:
            assert alpha < 1 and alpha > 0, 'invalid alpha: {}'.format(alpha)
            self.alpha = torch.zeros(n_classes)
            self.alpha[0] = alpha
            self.alpha[1:] += (1-alpha)
        self.softmax = softmax

    def forward(self, x, target, mask=None):
        '''compute focal loss
        x: N C or NCHW
        target: N, or NHW

        Args:
            x ([type]): [description]
            target ([type]): [description]
        '''

        if x.dim() > 2:
            pred = x.view(x.size(0), x.size(1), -1)
            pred = pred.transpose(1, 2)
            pred = pred.contiguous().view(-1, x.size(1))
        else:
            pred = x

        target = target.view(-1, 1)

        if self.softmax:
            pred_softmax = F.softmax(pred, 1)
        else:
            pred_softmax = pred
        pred_softmax = pred_softmax.gather(1, target).view(-1)
        pred_logsoft = pred_softmax.clamp(1e-6).log()
        self.alpha = self.alpha.to(x.device)
        alpha = self.alpha.gather(0, target.squeeze())
        loss = - (1-pred_softmax).pow(self.gamma)
        loss = loss * pred_logsoft * alpha
        if mask is not None:
            if len(mask.size()) > 1:
                mask = mask.view(-1)
            loss = (loss * mask).sum() / mask.sum()
            return loss
        else:
            return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, n_classes, epsilon=1e-6):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes
        self.epsilon = epsilon

    def forward(self, logits, targets):

        probs = logits.squeeze(2).squeeze(2)
        targets = targets.squeeze(2).squeeze(1)

        one_hot_targets = F.one_hot(targets, num_classes=logits.shape[1]).float()
        intersection = (probs * one_hot_targets).sum(dim=0)   # shape: (C,)
        cardinality  = probs.sum(dim=0) + one_hot_targets.sum(dim=0)  # shape: (C,)

        dice_per_class = (2. * intersection + self.epsilon) / (cardinality + self.epsilon)
        dice_loss = 1. - dice_per_class.mean()

        return dice_loss


class ULoss(nn.Module):
    def __init__(self, n_classes, gamma=1, alpha=0.8, softmax=True):
        super(ULoss, self).__init__()
        self.gamma = gamma
        self.n_classes = n_classes

        if isinstance(alpha, list):
            assert len(alpha) == n_classes, 'len(alpha)!=n_classes: {} vs. {}'.format(
                len(alpha), n_classes)
            self.alpha = torch.Tensor(alpha)
        elif isinstance(alpha, np.ndarray):
            assert alpha.shape[0] == n_classes, 'len(alpha)!=n_classes: {} vs. {}'.format(
                len(alpha), n_classes)
            self.alpha = torch.from_numpy(alpha)
        else:
            assert alpha < 1 and alpha > 0, 'invalid alpha: {}'.format(alpha)
            self.alpha = torch.zeros(n_classes)
            self.alpha[0] = alpha
            self.alpha[1:] += (1-alpha)
        self.softmax = softmax

    def forward(self, x, target, mask=None):
        '''compute focal loss
        x: N C or NCHW
        target: N, or NHW

        Args:
            x ([type]): [description]
            target ([type]): [description]
        '''

        evidence = torch.nn.functional.softplus(x)
        ualpha = evidence + 1
        strength = torch.sum(ualpha, dim=1, keepdim=True) + 1e-6  # A
        num_classes = ualpha.size(1)
        N, H, W = target.size()
        ignore_mask = (target == 0).unsqueeze(1)
        targets_copy = target.clone()
        targets_copy[targets_copy == 0] = 0
        assert target.min() >= 0 and target.max() < num_classes
        digamma_strength = torch.digamma(strength)
        digamma_ualpha = torch.digamma(ualpha)
        
        
        target_one_hot = torch.zeros(N, num_classes,  H, W, device=ualpha.device)
        target_one_hot.scatter_(1, targets_copy.unsqueeze(1), 1)
        loss = (
                target_one_hot * (torch.digamma(strength) - torch.digamma(ualpha))
        ).sum(dim=1)

        if ignore_mask.sum() > 0:
            uloss = loss * ignore_mask.squeeze(1)
            uloss = uloss.sum() / ignore_mask.sum()
        else:
            uloss = loss.mean()
        return uloss 