"""Retain host residual/write functions and remove attention read-only parameters."""

import copy
import torch
from torch import nn

from qstreams_v2_32.controllers import HC, MHC, GR, rms, stat_dtype


def cloned_parameter(value):
    return nn.Parameter(value.detach().clone())


class HCResidualWrite(nn.Module):
    def __init__(self, source: HC):
        super().__init__()
        self.norm = copy.deepcopy(source.norm)
        self.static_alpha = cloned_parameter(source.static_alpha[:, 1:])
        self.alpha_projection = cloned_parameter(source.alpha_projection[:, 1:])
        self.alpha_scale = cloned_parameter(source.alpha_scale)
        self.static_beta = cloned_parameter(source.static_beta)
        self.beta_projection = cloned_parameter(source.beta_projection)
        self.beta_scale = cloned_parameter(source.beta_scale)

    def forward(self, h):
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            z = self.norm(h)
            alpha = self.static_alpha + self.alpha_scale * torch.tanh(z @ self.alpha_projection)
            beta = self.static_beta + self.beta_scale * torch.tanh(z @ self.beta_projection)
            mix = alpha.transpose(-1, -2)
            return h, mix @ h, beta, {'write': beta, 'mix': mix}


class MHCResidualWrite(nn.Module):
    def __init__(self, source: MHC):
        super().__init__()
        self.n, self.eps, self.iterations = source.n, source.eps, source.iterations
        self.dynamic_projection = cloned_parameter(source.dynamic_projection[:, self.n:])
        self.bias = cloned_parameter(source.bias[self.n:])
        self.scales = cloned_parameter(source.scales[1:])

    def forward(self, h):
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            z = rms(h.flatten(-2), self.eps) @ self.dynamic_projection
            post, res = z.split((self.n, self.n * self.n), -1)
            bpost, bres = self.bias.split((self.n, self.n * self.n))
            post = 2 * torch.sigmoid(self.scales[0] * post + bpost)
            logp = (self.scales[1] * res + bres).reshape(*h.shape[:-2], self.n, self.n)
            for _ in range(self.iterations):
                logp = logp - torch.logsumexp(logp, dim=-2, keepdim=True)
                logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
            mix = logp.exp()
            return h, mix @ h, post, {'write': post, 'mix': mix}


class GRResidualWrite(nn.Module):
    def __init__(self, source: GR):
        super().__init__()
        self.n, self.eps = source.n, source.eps
        self.norm_gain = cloned_parameter(source.norm_gain)
        self.write = copy.deepcopy(source.write)

    def forward(self, h):
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            normalized = rms(h, self.eps) * self.norm_gain
            write = 2 * torch.sigmoid(self.write(normalized.flatten(-2)) / self.n)
            # The host attention_norm is Identity; do not add a second normalization.
            return normalized, h, write, {'write': write}


def residual_write_only(source):
    for original, replacement in ((HC, HCResidualWrite), (MHC, MHCResidualWrite),
                                   (GR, GRResidualWrite)):
        if isinstance(source, original):
            return replacement(source)
    raise TypeError(type(source).__name__)
