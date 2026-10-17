"""Exact terminal task graph: one output, all required host read dependencies."""
from __future__ import annotations

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from qstreams_v2_32.controllers import HC, MHC, GR, rms, stat_dtype
from qstreams_v2_32.boundaries import gr_barrier


def _parameter(value: Tensor) -> nn.Parameter:
    return nn.Parameter(value.detach().clone().contiguous(), requires_grad=value.requires_grad)


class TerminalHC(nn.Module):
    def __init__(self, old: HC) -> None:
        super().__init__()
        self.n, self.index, self.norm = old.n, old.index, old.norm
        self.static_alpha = _parameter(old.static_alpha[:, :2])
        self.alpha_projection = _parameter(old.alpha_projection[:, :2])
        self.static_beta = _parameter(old.static_beta[:1])
        self.beta_projection = old.beta_projection
        self.alpha_scale, self.beta_scale = old.alpha_scale, old.beta_scale

    def forward(self, h: Tensor) -> tuple:
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            z = self.norm(h)
            alpha = self.static_alpha+self.alpha_scale*torch.tanh(z@self.alpha_projection)
            beta = self.static_beta+self.beta_scale*torch.tanh(z[..., :1, :]@self.beta_projection)
            mixed = alpha.transpose(-1, -2)@h
            return mixed[..., 0, :], mixed[..., 1:, :], beta, {
                'read': alpha[..., 0], 'write': beta,
                'mix': alpha[..., 1:].transpose(-1, -2), 'mix_output_slots': [0],
                'write_output_slots': [0]}


class TerminalMHC(nn.Module):
    def __init__(self, old: MHC) -> None:
        super().__init__()
        self.n, self.eps, self.iterations = old.n, old.eps, old.iterations
        indices = list(range(self.n+1))+list(range(2*self.n, 2*self.n+self.n*self.n))
        self.dynamic_projection = _parameter(old.dynamic_projection[:, indices])
        self.bias = _parameter(old.bias[indices])
        self.scales = old.scales

    def forward(self, h: Tensor) -> tuple:
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            z = rms(h.flatten(-2), self.eps)@self.dynamic_projection
            pre, post, residual = z.split((self.n, 1, self.n*self.n), -1)
            bpre, bpost, bres = self.bias.split((self.n, 1, self.n*self.n))
            pre = torch.sigmoid(self.scales[0]*pre+bpre)
            post = 2*torch.sigmoid(self.scales[1]*post+bpost)
            logp = (self.scales[2]*residual+bres).reshape(*h.shape[:-2], self.n, self.n)
            # Keep all rows/columns: even unobserved outputs affect normalization.
            for _ in range(self.iterations):
                logp = logp-torch.logsumexp(logp, dim=-2, keepdim=True)
                logp = logp-torch.logsumexp(logp, dim=-1, keepdim=True)
            mix = logp.exp()
            return (pre[..., None]*h).sum(-2), mix[..., :1, :]@h, post, {
                'read': pre, 'write': post, 'mix': mix,
                'mix_output_slots': [0, 1, 2, 3], 'residual_output_slots': [0],
                'write_output_slots': [0], 'full_mix_required_for_normalization': True}


class TerminalGR(nn.Module):
    def __init__(self, old: GR) -> None:
        super().__init__()
        self.n, self.d, self.eps = old.n, old.d, old.eps
        self.materialize = old.materialize
        self.norm_gain = old.norm_gain
        self.read_down, self.read_up = old.read_down, old.read_up
        self.write = nn.Linear(self.n*self.d, 1, bias=False, device='meta', dtype=old.write.weight.dtype)
        self.write.weight = _parameter(old.write.weight[:1])

    def forward(self, h: Tensor) -> tuple:
        with torch.autocast(h.device.type, enabled=False):
            h = h.to(stat_dtype(h))
            z = rms(h, self.eps)*self.norm_gain
            if self.materialize:
                z = gr_barrier(z)
            flat = z.flatten(-2)
            gates = torch.sigmoid(self.read_up(F.silu(self.read_down(flat)/self.n))).reshape_as(h)
            write = 2*torch.sigmoid(self.write(flat)/self.n)
            return (gates*z).mean(-2), h[..., :1, :], write, {
                'read': gates, 'write': write, 'write_output_slots': [0]}


def terminal_controller(old: nn.Module) -> nn.Module:
    for cls, replacement in ((HC, TerminalHC), (MHC, TerminalMHC), (GR, TerminalGR)):
        if isinstance(old, cls):
            return replacement(old)
    raise TypeError('Only an unmodified host FFN controller can be trimmed')
