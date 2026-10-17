"""Per-destination native writes and the derivative of complete-sequence CE.

Method provenance: Yang (2026), arXiv:2607.16254v1, native FFN gain and
write-gradient alignment. This implementation changes the objective to mean
next-token CE and resolves the write into actual residual destinations.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import copy
import math
from typing import Iterator

import torch
from torch.nn import functional as F

from qstreams_v2_32.training import rng_state, restore_rng
from qstreams_attn_transfer_r3.model import JointFFNDecoder
from qstreams_attn_transfer_r5.model import IndependentFFNDecoder
from qstreams_attn_transfer_tc1.model import PrunedJointFFNDecoder, PrunedIndependentFFNDecoder


ALLOWED_TYPES = (JointFFNDecoder, IndependentFFNDecoder,
                 PrunedJointFFNDecoder, PrunedIndependentFFNDecoder)
GAINS = (0.0, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0)


@dataclass(frozen=True)
class Target:
    """One zero-based layer, with actual destination slots; None means baseline."""
    layer: int
    slots: tuple[int, ...]

    @property
    def name(self) -> str:
        return f"L{self.layer+1:02d}-" + ("all" if len(self.slots) > 1 else f"s{self.slots[0]}")


def inventory(model) -> list[tuple[int, ...]]:
    if type(model) not in ALLOWED_TYPES:
        raise ValueError("SD1 only supports the four declared joint/independent architectures")
    if (model.runtime.compiled or model._compiled_hidden is not None
            or model._compiled_inference is not None):
        raise ValueError("SD1 requires the original eager full-sequence path")
    identity = model.method_identity()
    if type(model) is IndependentFFNDecoder and model.readout != "sum":
        raise ValueError("Main-readout evaluation requires the accepted physically pruned TC1 class")
    pruned = type(model) in (PrunedJointFFNDecoder, PrunedIndependentFFNDecoder)
    if pruned != bool(identity.get("terminal_pruning", {}).get("physical_parameters_removed")):
        raise ValueError("Terminal branch inventory does not match method identity")
    return [(0,) if pruned and i == len(model.layers)-1 else (0, 1, 2, 3)
            for i in range(len(model.layers))]


def targets_from_inventory(slots_by_layer: list[tuple[int, ...]]) -> list[Target]:
    targets = []
    for i, slots in enumerate(slots_by_layer):
        if slots not in ((0,), (0, 1, 2, 3)):
            raise ValueError("Unexpected live destination inventory")
        targets.extend(Target(i, (s,)) for s in slots)
        if len(slots) > 1:
            targets.append(Target(i, slots))
    return targets


def evaluation_copy(model):
    inventory(model)
    result = copy.deepcopy(model)
    result.eval().requires_grad_(False)
    # Parameter gradients belong to training and are not inputs to this study.
    for p in result.parameters():
        p.grad = None
    return result


@contextmanager
def preserved_state(model) -> Iterator[None]:
    """Restore RNG and flags even after an exception; autograd never fills p.grad."""
    state = rng_state()
    flags = {m: m.training for m in model.modules()}
    reqs = {p: p.requires_grad for p in model.parameters()}
    try:
        model.eval().requires_grad_(False)
        yield
    finally:
        for p, flag in reqs.items():
            p.requires_grad_(flag)
        for m, flag in flags.items():
            m.training = flag
        restore_rng(state)


class NativeWriteAdapter:
    """Intercept the actual FFN output, at residual precision, before addition.

These four architectures have plain residual writes (no C/post controllers).
The upstream FFN, attention, readout and all downstream recomputation are intact.
In gradient mode independent unit gains keep a graph with frozen parameters.
"""
    def __init__(self, model, target: Target | None = None, gain: float = 1.0,
                 *, gradient: bool = False):
        self.model, self.target, self.gain, self.gradient = model, target, float(gain), gradient
        self.slots = inventory(model)
        if not math.isfinite(self.gain) or not 0 <= self.gain <= 2:
            raise ValueError("Gain outside the declared [0,2] dose range")
        if target is None and self.gain != 1:
            raise ValueError("A nonidentity gain needs an explicit target")
        if target is not None and target not in targets_from_inventory(self.slots):
            raise ValueError("Unplanned layer/destination, including a pruned branch")
        if gradient and (target is not None or self.gain != 1):
            raise ValueError("The directional field is measured at the native point only")
        self.records, self.handles = [], []

    def _hook(self, index):
        def apply(module, inputs, output):
            if len(self.records) != index:
                raise RuntimeError("Each FFN must be invoked exactly once in layer order")
            if not isinstance(output, torch.Tensor):
                raise TypeError("Expected one FFN tensor")
            # The historical loop casts this value to the FP32 residual before
            # addition. Gain scaling is applied *after* that same cast, avoiding
            # an accidental BF16 gain/activation rounding intervention.
            native = output.to(self.model.embedding.weight.dtype)
            singleton = native.ndim == 3
            w = native.unsqueeze(-2) if singleton else native
            if w.ndim != 4 or w.shape[-2] != len(self.slots[index]):
                raise ValueError("Observed write shape disagrees with live slots")
            alpha = None
            if self.gradient:
                alpha = torch.ones(len(self.slots[index]), device=w.device,
                                   dtype=w.dtype, requires_grad=True)
                update = w * alpha.view(1, 1, -1, 1)
            elif self.target is not None and self.target.layer == index and self.gain != 1:
                alpha = torch.ones(len(self.slots[index]), device=w.device, dtype=w.dtype)
                for s in self.target.slots:
                    alpha[self.slots[index].index(s)] = self.gain
                update = w * alpha.view(1, 1, -1, 1)
            else:
                update = w
            if not bool(torch.isfinite(update).all()):
                raise FloatingPointError("Nonfinite native or scaled write")
            self.records.append({"layer": index+1, "slots": self.slots[index],
                                 "native": w, "update": update, "alpha": alpha})
            return update.squeeze(-2) if singleton else update
        return apply

    def __enter__(self):
        try:
            for i, layer in enumerate(self.model.layers):
                self.handles.append(layer.joint_ffn.register_forward_hook(self._hook(i)))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def complete(self):
        if len(self.records) != len(self.slots):
            raise RuntimeError("Incomplete forward write inventory")


def _ce(logits, labels):
    if logits.shape[:-1] != labels.shape or labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError("SD1 uses one complete sequence and aligned next-token targets")
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Nonfinite logits")
    value = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten(), reduction="mean")
    if not bool(torch.isfinite(value)):
        raise FloatingPointError("Nonfinite loss")
    return value


def forward_ce(model, ids, labels, target: Target | None = None, gain: float = 1.0) -> float:
    with preserved_state(model), torch.no_grad(), NativeWriteAdapter(model, target, gain) as adapter:
        loss = _ce(model(ids, return_logits=True).logits, labels)
        adapter.complete()
        return float(loss)


def signed_field(model, ids, labels) -> dict:
    """One backward pass returns all partial gain derivatives at alpha=1.

Positive S=-d(CE)/d(alpha) denotes locally helpful strengthening. The CE is
already averaged over tokens; summing w*g must NOT divide by tokens again.
"""
    with preserved_state(model), torch.enable_grad(), NativeWriteAdapter(model, gradient=True) as adapter:
        logits = model(ids, return_logits=True).logits
        loss = _ce(logits, labels)
        adapter.complete()
        updates = [r["update"] for r in adapter.records]
        alphas = [r["alpha"] for r in adapter.records]
        grads = torch.autograd.grad(loss, updates + alphas, allow_unused=False)
        rows = []
        for i, (record, g) in enumerate(zip(adapter.records, grads[:len(updates)])):
            w, g = record["native"].detach().double(), g.detach().double()
            if not bool(torch.isfinite(g).all()):
                raise FloatingPointError("Nonfinite activation gradient")
            dot = (w*g).sum((0, 1, 3)); wn = w.square().sum((0, 1, 3)); gn = g.square().sum((0, 1, 3))
            alpha_g = grads[len(updates)+i].detach().double()
            for j, slot in enumerate(record["slots"]):
                den = float((wn[j]*gn[j]).sqrt())
                rows.append({"layer": i+1, "slot": slot,
                    "ce_gain_derivative": float(dot[j]), "signed_utility": -float(dot[j]),
                    "autograd_gain_derivative": float(alpha_g[j]),
                    "write_squared_norm": float(wn[j]), "gradient_squared_norm": float(gn[j]),
                    "write_gradient_cosine": float(dot[j])/den if den else None,
                    "benefit_cosine": -float(dot[j])/den if den else None,
                    "cosine_defined": den > 0, "coordinates": w[..., j, :].numel(),
                    "write_rms": math.sqrt(float(wn[j])/w[..., j, :].numel())})
        return {"schema": "sd1-native-direction-window", "objective": "mean_next_token_CE",
                "targets": labels.numel(), "baseline_ce": float(loss.detach()), "rows": rows,
                "layer_joint_signed_utility": [math.fsum(r["signed_utility"] for r in rows if r["layer"] == i+1)
                                               for i in range(len(updates))],
                "missing_terminal_slots_are_pruned_not_zero": True}


def finite_difference(model, ids, labels, target: Target, epsilon: float) -> dict:
    if not 0 < epsilon <= 1:
        raise ValueError("Positive symmetric epsilon within [0,2] required")
    minus = forward_ce(model, ids, labels, target, 1-epsilon)
    plus = forward_ce(model, ids, labels, target, 1+epsilon)
    return {"layer": target.layer+1, "slots": list(target.slots), "epsilon": epsilon,
            "ce_minus": minus, "ce_plus": plus, "ce_gain_derivative_fd": (plus-minus)/(2*epsilon)}
