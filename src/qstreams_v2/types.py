from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from torch import Tensor

@dataclass(frozen=True)
class ModelInputs:
    token_ids: Tensor
    positions: Tensor | None = None
@dataclass(frozen=True)
class LMTargets:
    token_ids: Tensor
@dataclass(frozen=True)
class BatchMetadata:
    window_ids: Tensor
    split: str
@dataclass
class KV:
    key: Tensor
    value: Tensor
@dataclass
class LayerCache:
    main: KV
@dataclass
class Cache:
    layers: list[LayerCache]
    length: int
    @property
    def nbytes(self):
        return sum(t.numel()*t.element_size() for l in self.layers for t in (l.main.key,l.main.value))
@dataclass
class ForwardResult:
    hidden: Tensor
    logits: Tensor | None
    cache: Cache | None
    traces: list[dict[str,Any]] | None
@dataclass
class LossResult:
    loss: Tensor
    ce: Tensor
