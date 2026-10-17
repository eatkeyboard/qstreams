"""Zero-initialized low-rank output deltas; the shared base remains trainable."""

import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F


class LowRankLinearDelta(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, *, seed: int,
                 device: torch.device | str | None = None,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= min(in_features, out_features):
            raise ValueError('LoRA rank must be an integer in [1, min(in_features, out_features)]')
        self.rank = rank
        # alpha == rank, so alpha/rank == 1; no dropout or extra bias.
        # Projection suffixes retain the host optimizer's matrix weight-decay policy.
        self.down_projection = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.up_projection = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        if not self.down_projection.is_meta:
            generator = torch.Generator(device='cpu').manual_seed(seed)
            initial = torch.empty(rank, in_features, device='cpu', dtype=torch.float32)
            initial.uniform_(-1 / math.sqrt(in_features), 1 / math.sqrt(in_features), generator=generator)
            with torch.no_grad():
                self.down_projection.copy_(initial)

    def forward(self, value: Tensor) -> Tensor:
        return F.linear(F.linear(value, self.down_projection), self.up_projection)


class LowRankOutputDelta(LowRankLinearDelta):
    def __init__(self, width: int, rank: int, *, seed: int,
                 device: torch.device | str | None = None,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__(width, width, rank, seed=seed, device=device, dtype=dtype)

