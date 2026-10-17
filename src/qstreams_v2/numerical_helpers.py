"""A1 separates strict implementation checks from declared BF16 error budgets."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
import gc
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .artifacts import atomic_json, file_hash, read_json, source_manifest, utc
from .config import ModelConfig, RuntimeConfig, digest, protocol
from .model import Decoder
from .training import configure_numerics
from .compile_guard import compilation_guard

class AuditDataset(Protocol):
    split: str
    context: int
    targets: int

    def __len__(self) -> int: ...
    def window(self, index: int) -> tuple[np.ndarray, np.ndarray]: ...

def _finite(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"Non-finite numerical-audit {name}")

def tensor_errors(actual: Tensor, reference: Tensor, *, atol: float, rtol: float) -> dict[str, Any]:
    """FP64 metric reductions; bounded chunks avoid large temporary double logits."""
    if actual.shape != reference.shape or not actual.numel():
        raise ValueError("Numerical audit shape mismatch")
    a, r = actual.detach().flatten(), reference.detach().flatten()
    squared_error = squared_ref = max_absolute = max_ratio = 0.
    for start in range(0, a.numel(), 1_048_576):
        x, y = a[start:start+1_048_576].double(), r[start:start+1_048_576].double()
        _finite(x, "actual tensor"); _finite(y, "reference tensor")
        delta = (x-y).abs()
        squared_error += float(delta.square().sum())
        squared_ref += float(y.square().sum())
        max_absolute = max(max_absolute, float(delta.max()))
        max_ratio = max(max_ratio, float((delta/(atol+rtol*y.abs())).max()))
    return {"logits_relative_l2": math.sqrt(squared_error)/max(math.sqrt(squared_ref), 1e-30),
            "max_absolute": max_absolute, "elementwise_bound_ratio": max_ratio,
            "strict_passed": max_ratio <= 1, "metric_dtype": "float64"}

def gradient_errors(actual: Mapping[str, Tensor], reference: Mapping[str, Tensor],
                    limits: Mapping[str, float], strict: Mapping[str, float]) -> dict[str, Any]:
    """Per-tensor and whole-model gates are both mandatory, never alternatives."""
    if not actual or actual.keys() != reference.keys():
        raise ValueError("Missing or unexpected numerical-audit gradients")
    rows: dict[str, Any] = {}
    squared_ref = squared_delta = 0.
    for name, ref in reference.items():
        value = actual[name]
        if value.shape != ref.shape or not ref.numel():
            raise ValueError(f"Gradient shape mismatch: {name}")
        r, a = ref.double(), value.double()
        _finite(r, name+" reference gradient"); _finite(a, name+" actual gradient")
        delta = float((a-r).norm()); norm = float(r.norm())
        absolute = limits["gradient_absolute_sqrt_n"]*math.sqrt(r.numel())
        bound = limits["gradient_relative"]*norm+absolute
        old = limits["legacy_gradient_relative"]*norm+absolute
        strict_ratio = float(((a-r).abs()/(strict["atol"]+strict["rtol"]*r.abs())).max())
        rows[name] = {"elements": ref.numel(), "delta_norm": delta, "reference_norm": norm,
                      "relative": delta/max(norm, 1e-30), "bound_ratio": delta/bound,
                      "legacy_bound_ratio": delta/old, "strict_elementwise_ratio": strict_ratio}
        squared_ref += norm*norm; squared_delta += delta*delta
    relative = math.sqrt(squared_delta)/max(math.sqrt(squared_ref), 1e-30)
    maximum = max(r["bound_ratio"] for r in rows.values())
    return {"parameters": rows, "maximum_bound_ratio": maximum,
            "legacy_exceedances": sum(r["legacy_bound_ratio"] > 1 for r in rows.values()),
            "whole_model_relative_l2": relative,
            "strict_passed": all(r["strict_elementwise_ratio"] <= 1 for r in rows.values()),
            "passed": maximum <= 1 and relative <= limits["gradient_global_relative_l2"],
            "metric_dtype": "float64"}

def ce_errors(actual: np.ndarray, reference: np.ndarray, limit: float) -> dict[str, Any]:
    """Do not conflate abs(mean(delta)) with mean(abs(delta)). Require both."""
    a, r = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.ndim != 1 or not len(a) or a.shape != r.shape:
        raise ValueError("CE audit requires matching nonempty window arrays")
    if not np.isfinite(a).all() or not np.isfinite(r).all():
        raise FloatingPointError("Non-finite CE in audit")
    delta = a-r
    signed = float(delta.mean()); mae = float(np.abs(delta).mean())
    return {"mean_signed": signed, "mean_CE_abs": abs(signed), "mean_window_CE_abs": mae,
            "window_absolute_q95": float(np.quantile(np.abs(delta), .95)),
            "window_absolute_max": float(np.abs(delta).max()),
            "legacy_window_exceedances": int((np.abs(delta) > limit).sum()),
            "signed_each_window": delta.tolist(), "passed": abs(signed) <= limit and mae <= limit}

def _batch(data: AuditDataset, start: int, count: int, device: str) -> tuple[Tensor, Tensor]:
    pairs = [data.window(i) for i in range(start, start+count)]
    return (torch.tensor(np.stack([p[0] for p in pairs]).astype(np.int64), device=device),
            torch.tensor(np.stack([p[1] for p in pairs]).astype(np.int64), device=device))

def _window_ce(logits: Tensor, targets: Tensor) -> np.ndarray:
    values = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
    return values.reshape_as(targets).double().mean(-1).cpu().numpy()

def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.compiler.reset()

def _model(config: ModelConfig, variant: str, state: dict, runtime: RuntimeConfig,
           device: str, reference: bool = False) -> Decoder:
    model = Decoder(config, variant, 19, runtime).to(device)
    model.load_state_dict(state); model.reference_attention = reference
    return model

def _gradients(model: Decoder, x: Tensor, y: Tensor, micro: int,
               check: Callable[[], None]) -> tuple[dict[str, Tensor], float]:
    if len(x) % micro:
        raise ValueError("Audit accumulation requires complete micro batches")
    model.train(); model.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0, len(x), micro):
        check()
        with compilation_guard(model.runtime.compiled and start==0):
            result = model.loss(x[start:start+micro], y[start:start+micro])
            loss = result.loss*(micro/len(x))
            _finite(loss.detach(), "loss")
            total += float(loss.detach()); loss.backward()
        del result, loss
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")
        _finite(parameter.grad, name)
        gradients[name] = parameter.grad.detach().cpu()
    return gradients, total

def _prefix(model: Decoder, data: AuditDataset, batch: int, check: Callable[[], None]) -> np.ndarray:
    model.eval(); values = []
    with torch.no_grad():
        for start in range(0, len(data), batch):
            check(); x, y = _batch(data, start, min(batch, len(data)-start), str(model.embedding.weight.device))
            hidden = model(x).hidden.flatten(0, 1); target = y.flatten()
            for offset in range(0, len(target), model.runtime.output_chunk):
                logits = model.logits(hidden[offset:offset+model.runtime.output_chunk])
                ce = F.cross_entropy(logits.float(), target[offset:offset+model.runtime.output_chunk], reduction="none")
                _finite(ce, "prefix CE")
                values.append(ce.reshape(-1, data.context).double().mean(-1).cpu().numpy())
                del logits, ce
            del hidden, x, y
    return np.concatenate(values)

