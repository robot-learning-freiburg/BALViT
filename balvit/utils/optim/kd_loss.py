from torch import nn
import torch
import numpy as np
import scipy
from kornia.enhance import image_histogram2d, histogram2d, histogram


class KD_Layer_Loss(nn.Module):
    def __init__(self, sim_type='mse', weighting=0.05):
        super(KD_Layer_Loss, self).__init__()
        self.sim_type = sim_type
        self.weighting = weighting
        self.initial_weighting = weighting
        self.decay_steps = 200
        self.conv_align = nn.Conv2d(1536, 96, kernel_size=1).cuda() # TODO
        if self.sim_type == 'mse':
            self.mse = nn.MSELoss()

    def forward(self, patch_embed, epoch=0):
        conv, linear = patch_embed[0][0], patch_embed[0][1]
        conv_updated = self.conv_align(conv.permute(1,0,2)).permute(1,0,2)
        if self.sim_type == 'kl':
            loss = nn.functional.kl_div(conv_updated, linear) # TODO
        elif self.sim_type == 'mse':
            loss = self.mse(conv_updated, linear)
        return loss * self.weighting

    def update_weights(self, epoch, max_epoch):
        if epoch > self.decay_steps:
            self.weighting = 0
        else:
            self.weighting = (self.initial_weighting * (1 - epoch / self.decay_steps) ** 0.5)


class KD_Simple_Loss(nn.Module):
    def __init__(self, sim_type='mse', weighting=0.05):
        super(KD_Simple_Loss, self).__init__()
        self.sim_type = sim_type
        # self.hist_nb_bins = 100
        self.weighting = weighting
        self.initial_weighting = weighting
        self.bins = torch.linspace(0, 1, 100).cuda()
        self.loop = 4
        self.mse = nn.MSELoss()

    def forward(self, patch_embed, epoch=0):
        conv, linear = patch_embed[0], patch_embed[1]
        mean_conv, std_conv = conv.mean(dim=1), conv.std(dim=1)
        mean_linear, std_linear = linear.mean(dim=1), linear.std(dim=1)

        loss = self.mse(mean_conv, mean_linear)
        loss += self.mse(std_conv, std_linear)
        return loss

    def update_weights(self, epoch, max_epoch):
        self.weighting = self.initial_weighting * (1 - epoch/max_epoch)


class KD_Hist_Loss(nn.Module):
    def __init__(self, sim_type='emd', weighting=0.05):
        super(KD_Hist_Loss, self).__init__()
        self.sim_type = sim_type
        # self.hist_nb_bins = 100
        self.weighting = weighting
        self.initial_weighting = weighting
        self.bins = torch.linspace(0, 1, 100).cuda()
        self.loop = 4

    def forward(self, patch_embed, epoch=0):
        conv, linear = patch_embed[0], patch_embed[1]
        hist_range = histogram_range(conv, linear)
        hist_linear = self.histogram_per_channel(linear, hist_range=hist_range)
        hist_conv = self.histogram_per_channel(conv, hist_range=hist_range)
        if self.sim_type == 'kl':
            layer_loss = nn.functional.kl_div(hist_linear, hist_conv, reduction="batchmean")
        elif self.sim_type == 'emd':
            layer_loss = earth_movers_distance(hist_linear, hist_conv)
        elif self.sim_type == 'bce':
            layer_loss = bce(hist_linear, hist_conv).mean()
        elif self.sim_type == "l1":
            layer_loss = torch.norm(hist_linear - hist_conv, p=1, dim=-1)
        elif self.sim_type == 'fr':
            layer_loss = torch.frobenius_norm(hist_linear - hist_conv, dim=-1)
        return layer_loss.mean() * self.weighting

    def update_weights(self, epoch, max_epoch):
        self.weighting = self.initial_weighting * (1 - epoch/max_epoch)

    def histogram_per_channel(self, data, hist_range) -> torch.Tensor:
        # https://kornia.readthedocs.io/en/latest/enhance.html#kornia.enhance.histogram

        data = data.permute(0, 2, 1).flatten(0, 1)
        # normalize data
        data = (data - hist_range[0].unsqueeze(1)) / (hist_range[1].unsqueeze(1) - hist_range[0].unsqueeze(1))
        # silverman's rule of thumb
        part = len(data) // self.loop
        out = []
        for i in range(self.loop):
            end = int((i + 1) * part) if i != (self.loop - 1) else len(data)
            bandwidth = bw_silverman(data[
                                     int(i * part): end])  # this is a very rough approximation, should add in re-implementation in kornia
            # compute kernel density function
            out.append(histogram(data[int(i * part): end], bandwidth=bandwidth, bins=self.bins))

        out = torch.vstack(out)
        # v1
        # out = torch.zeros((data.shape[0], self.hist_nb_bins), dtype=torch.float).to(data.device)
        # for b in range(data.shape[0]):
        #     out[b] = image_histogram2d(data[b, :], min=hist_range[0].item(),
        #                                max=hist_range[1].item(), n_bins=self.hist_nb_bins, bandwidth=None,
        #                                centers=None, return_pdf=False, kernel='triangular', eps=1e-10)[0]

        return out


def bw_silverman(data):
    # retrieved from https://medium.com/@billchen2k/kernel-density-estimation-with-python-from-scratch-c200b187b6c4
    # def _select_sigma(x):
    #     normalizer = 1.349
    #     iqr = (scipy.stats.scoreatpercentile(x, 75) - scipy.stats.scoreatpercentile(x, 25)) / normalizer
    #     std_dev = torch.std(x, axis=0, ddof=1)
    #     return np.minimum(std_dev, iqr) if iqr > 0 else std_dev

    # sigma = _select_sigma(data.detach().cpu().numpy())
    sigma = data.std()
    n = len(data)
    return 0.9 * sigma * n ** (-0.2)


def bce(x, y):
    return -(y * torch.log(x + 1e-6) + (1 - y) * torch.log((1 - x) + 1e-6))


def histogram_range(conv, linear):
    conv_linear = torch.cat((conv, linear), dim=1)
    return [conv_linear.min(dim=1)[0].flatten(), conv_linear.max(dim=1)[0].flatten()]


# Adapted from: https://github.com/bramtoula/vdna/blob/feature/add-dinov2/src/vdna/utils/stats.py
# version by Benjamin Bramtoula
def earth_movers_distance(hist1: torch.Tensor, hist2: torch.Tensor) -> torch.Tensor:
    # Expects histograms of same shape. Will normalise them.
    # Each row is a histogram. The result has the EMD for each row comparison.
    hist1 = hist1 / torch.sum(hist1, dim=1, dtype=torch.double, keepdim=True)
    hist2 = hist2 / torch.sum(hist2, dim=1, dtype=torch.double, keepdim=True)
    diff = hist1 - hist2
    y = torch.cumsum(diff, dim=1)
    return torch.sum(torch.abs(y), dim=1)


# Adapted from https://github.com/bioinf-jku/TTUR/blob/master/fid.py
# Stable version by Dougal J. Sutherland
def frechet_distance_multidim(
        mu1: torch.Tensor, sigma1: torch.Tensor, mu2: torch.Tensor, sigma2: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    from scipy.linalg import sqrtm
    device = mu1.device
    mu1 = mu1.cpu().numpy()
    mu2 = mu2.cpu().numpy()
    sigma1 = sigma1.cpu().numpy()
    sigma2 = sigma2.cpu().numpy()

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ("fid calculation produces singular product; " "adding %s to diagonal of cov estimates") % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=5e-3):
            m = np.max(np.abs(covmean.imag))
            print("WARNING! Imaginary component {} in FD computation".format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    fd = torch.tensor(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean).to(device)
    return fd


def frechet_distance_1d(mu1: torch.Tensor, var1: torch.Tensor, mu2: torch.Tensor, var2: torch.Tensor) -> torch.Tensor:
    # Expects mus and sigmas to be numpy arrays where each row will lead to a frechet distance
    return torch.square(mu1 - mu2) + var1 + var2 - 2 * torch.sqrt(var1 * var2)
