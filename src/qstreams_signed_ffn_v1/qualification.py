"""Frozen SD1 qualification rules and evaluation helpers, with no dispatch."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import time

import numpy as np
import torch

from qstreams_v2_32.training import rng_state
from .directions import (NativeWriteAdapter, Target, _ce, finite_difference,
                         forward_ce, inventory, preserved_state, signed_field,
                         targets_from_inventory)

RULES = {
    "reference_ce_abs_mean_max": .0005,
    "reference_ce_mean_abs_max": .0005,
    "reference_relative_logits_max": .01,
    "dot_rtol": 2e-5, "dot_atol": 2e-8,
    "fd_epsilon": [.01, .02], "fd_layers_one_based": [1, 8, 16],
    "fd_window": 0, "fd_precision": "fp32",
    "fd_roundoff_multiplier": 8,
    "fd_rule": "abs(autograd-FD(h)) <= abs(FD(h)-FD(2h)) + 8*eps32*max(1,abs(four CEs))/h",
    "no_op_alpha1_repeat_causal": "bitwise exact",
    "actual_forward_operator": "aten::_scaled_dot_product_flash_attention",
    "actual_backward_operator": "aten::_scaled_dot_product_flash_attention_backward",
    "allocated_gib_max": 28, "reserved_gib_max": 30,
}


def same_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str((tensor.shape, tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def dot_passes(row):
    dot, direct = row["ce_gain_derivative"], row["autograd_gain_derivative"]
    return math.isfinite(dot+direct) and abs(dot-direct) <= RULES["dot_atol"]+RULES["dot_rtol"]*abs(direct)


def fd_decision(derivative, fine, coarse):
    """A fixed truncation/roundoff allowance; small signs stay unresolved."""
    h = RULES["fd_epsilon"][0]
    if fine["epsilon"] != h or coarse["epsilon"] != 2*h:
        raise ValueError("Unplanned finite-difference spacing")
    values = [r[k] for r in (fine, coarse) for k in ("ce_minus", "ce_plus")]
    if not all(math.isfinite(v) for v in values+[derivative]):
        raise FloatingPointError("Nonfinite finite-difference evidence")
    f = (fine["ce_plus"]-fine["ce_minus"])/(2*h)
    c = (coarse["ce_plus"]-coarse["ce_minus"])/(4*h)
    tolerance = abs(f-c)+RULES["fd_roundoff_multiplier"]*2**-23*max(1., *(abs(v) for v in values))/h
    return {"fine_derivative": f, "coarse_derivative": c,
            "autograd_derivative": derivative, "absolute_error": abs(derivative-f),
            "allowance": tolerance, "passed": abs(derivative-f) <= tolerance,
            "finite_difference_sign_resolved": abs(f) > tolerance,
            "resolution_note": "Agreement within this allowance does not resolve smaller directional signs"}


def arm_target(arm):
    return None if arm["layer"] is None else Target(arm["layer"]-1, tuple(arm["slots"]))


def window(ds, index, device):
    x, y = ds.window(index)
    return (torch.tensor(x, dtype=torch.long, device=device)[None],
            torch.tensor(y, dtype=torch.long, device=device)[None])


def logits(model, x, target=None, gain=1., *, gradient=False):
    with preserved_state(model), torch.set_grad_enabled(gradient), NativeWriteAdapter(model, target, gain, gradient=gradient) as adapter:
        output = model(x, return_logits=True).logits
        adapter.complete()
        return output.detach()


def memory_check():
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if allocated > RULES["allocated_gib_max"]*2**30 or reserved > RULES["reserved_gib_max"]*2**30:
        raise MemoryError("SD1 resource bound exceeded")
    return {"allocated_bytes": allocated, "reserved_bytes": reserved}


def qualify(model, ds, plan, entry):
    if plan["qualification"]["rules"] != RULES:
        raise RuntimeError("Qualification formula changed")
    before, random_before = state_digest(model), rng_state()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    device = next(model.parameters()).device
    windows, native_fields, probes, timing = [], [], [], {}
    for index in plan["qualification_windows"]:
        x, y = window(ds, index, device)
        with preserved_state(model), torch.no_grad():
            original = model(x, return_logits=True).logits
        noop, unit, repeated = logits(model, x), logits(model, x, gradient=True), logits(model, x)
        changed = x.clone(); changed[:, 512:] = (changed[:, 512:]+1) % model.config.vocab
        causal = logits(model, changed)
        runtime = model.runtime
        try:
            model.runtime = replace(runtime, precision="fp32")
            reference = logits(model, x)
        finally:
            model.runtime = runtime
        den = float(torch.linalg.vector_norm(reference.double()))
        if den == 0:
            raise FloatingPointError("Undefined logits relative norm")
        torch.cuda.synchronize(); tick = time.perf_counter()
        field = signed_field(model, x, y)
        torch.cuda.synchronize(); field["seconds"] = time.perf_counter()-tick
        field["window"] = index
        native_fields.append(field)
        windows.append({"window": index, "ce_bf16": float(_ce(original, y)),
            "ce_fp32": float(_ce(reference, y)),
            "relative_logits_l2": float(torch.linalg.vector_norm((original-reference).double()))/den,
            "noop_exact": torch.equal(original, noop), "alpha1_exact": torch.equal(original, unit),
            "repeat_exact": torch.equal(original, repeated),
            "causal_exact": torch.equal(original[:, :512], causal[:, :512]),
            "field_ce_exact": field["baseline_ce"] == float(_ce(original, y))})
        del original, noop, unit, repeated, causal, reference
        memory_check()
    x, y = window(ds, 0, device)
    # Every planned dose is measured once, on the same qualification window.
    # Repeat/causal checks cover both endpoints at all predeclared anchors.
    for arm in entry["arms"]:
        target = arm_target(arm)
        torch.cuda.synchronize(); tick = time.perf_counter()
        value = forward_ce(model, x, y, target, arm["gain"])
        torch.cuda.synchronize(); timing[arm["name"]] = time.perf_counter()-tick
        if arm["layer"] in RULES["fd_layers_one_based"] and arm["gain"] in (0., 2.):
            a, b = logits(model, x, target, arm["gain"]), logits(model, x, target, arm["gain"])
            changed = x.clone(); changed[:, 512:] = (changed[:, 512:]+1) % model.config.vocab
            c = logits(model, changed, target, arm["gain"])
            probes.append({"arm": arm["name"], "ce": value, "repeat_exact": torch.equal(a, b),
                           "causal_exact": torch.equal(a[:, :512], c[:, :512])})
            del a, b, c
        memory_check()
    runtime = model.runtime
    fd_rows = []
    try:
        model.runtime = replace(runtime, precision="fp32")
        reference_field = signed_field(model, x, y)
        for target in targets_from_inventory(inventory(model)):
            if target.layer+1 not in RULES["fd_layers_one_based"]:
                continue
            derivative = math.fsum(r["ce_gain_derivative"] for r in reference_field["rows"]
                                  if r["layer"] == target.layer+1 and r["slot"] in target.slots)
            fine, coarse = [finite_difference(model, x, y, target, e) for e in RULES["fd_epsilon"]]
            fd_rows.append({"layer": target.layer+1, "slots": list(target.slots),
                            "fine": fine, "coarse": coarse, "decision": fd_decision(derivative, fine, coarse)})
    finally:
        model.runtime = runtime
    operators = {}
    for name, action in (("forward", lambda: forward_ce(model, x, y)),
                         ("gradient", lambda: signed_field(model, x, y))):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
            action()
        operators[name] = sorted(e.key for e in profile.key_averages() if "scaled_dot_product" in e.key)
    errors = [r["ce_bf16"]-r["ce_fp32"] for r in windows]
    gates = {"noop_alpha_repeat_causal": all(all(r[k] for k in ("noop_exact", "alpha1_exact", "repeat_exact", "causal_exact", "field_ce_exact")) for r in windows),
        "ce_abs_mean": abs(math.fsum(errors)/len(errors)) <= RULES["reference_ce_abs_mean_max"],
        "ce_mean_abs": math.fsum(abs(e) for e in errors)/len(errors) <= RULES["reference_ce_mean_abs_max"],
        "relative_logits": max(r["relative_logits_l2"] for r in windows) <= RULES["reference_relative_logits_max"],
        "dot_alpha": all(dot_passes(r) for f in native_fields+[reference_field] for r in f["rows"]),
        "finite_difference": all(r["decision"]["passed"] for r in fd_rows),
        "intervention_probes": bool(probes) and all(r["repeat_exact"] and r["causal_exact"] for r in probes),
        "forward_backend": RULES["actual_forward_operator"] in operators["forward"],
        "backward_backend": RULES["actual_backward_operator"] in operators["gradient"],
        "state_unchanged": before == state_digest(model), "rng_restored": same_tree(random_before, rng_state()),
        "no_parameter_gradients": all(p.grad is None and not p.requires_grad for p in model.parameters())}
    return {"status": "passed" if all(gates.values()) else "failed", "gates": gates,
        "windows": windows, "native_fields": native_fields, "fp32_field_window0": reference_field,
        "finite_differences": fd_rows, "endpoint_probes": probes, "operators": operators,
        "arm_seconds": timing, "memory": memory_check(), "seconds": time.perf_counter()-started}
