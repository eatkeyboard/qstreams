"""Source-bound full and basic v2 audit scopes; finite deviations are disclosed."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import replace
import math
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from .artifacts import atomic_json, file_hash, read_json, utc
from .config import protocol
from .artifacts import source_manifest
from .config import ModelConfig, RuntimeConfig, digest
from .numerical_helpers import (AuditDataset, _batch, _cleanup, _finite, _gradients, _model, _prefix,
                           _window_ce, ce_errors, gradient_errors as _gradient_errors, tensor_errors)
from .training import configure_numerics
def gradient_errors(actual: dict, reference: dict, limits: dict, strict: dict) -> dict:
    value = _gradient_errors(actual, reference, limits, strict)
    value["legacy_whole_model_2pct_passed"] = value["whole_model_relative_l2"] <= .02
    value["active_whole_model_limit"] = limits["gradient_global_relative_l2"]
    value["active_per_tensor_relative_term"] = limits["gradient_relative"]
    for name, row in value["parameters"].items():
        previous_bound = .05*row["reference_norm"] + limits["gradient_absolute_sqrt_n"]*math.sqrt(reference[name].numel())
        row["legacy_A3_bound_ratio"] = row["delta_norm"]/previous_bound
    value["legacy_A3_per_tensor_exceedances"] = sum(r["legacy_A3_bound_ratio"] > 1 for r in value["parameters"].values())
    value["interpretation"] = gradient_geometry(actual, reference, value["parameters"])
    return value
def window_ce(logits: Tensor, targets: Tensor) -> np.ndarray:
    """Reference double logits retain double CE; production float CE stays unchanged."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("CE target shape mismatch")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    values = F.cross_entropy(logits.to(dtype).flatten(0, 1), targets.flatten(), reduction="none")
    _finite(values, "window CE")
    return values.reshape_as(targets).double().mean(-1).cpu().numpy()
def vector_errors(actual: Tensor, reference: Tensor, limits: dict,
                  elementwise: dict) -> dict[str, Any]:
    """A small global error never excuses a bad token or an all-zero reference."""
    if actual.shape != reference.shape or actual.ndim < 2 or not actual.numel():
        raise ValueError("Matching nonempty token-by-vocabulary tensors required")
    vocab = actual.shape[-1]
    a, r = actual.detach().reshape(-1, vocab), reference.detach().reshape(-1, vocab)
    error_square = reference_square = maximum_absolute = maximum_old_ratio = 0.
    old_exceedances = failed_tokens = zero_tokens = 0
    maximum_token_ratio = 0.; relative_each: list[float | None] = []
    for start in range(0, len(a), max(1, 1_048_576//vocab)):
        n = max(1, 1_048_576//vocab)
        x, y = a[start:start+n].double(), r[start:start+n].double()
        _finite(x, "actual forward"); _finite(y, "reference forward")
        delta = x-y; dn = delta.norm(dim=-1); rn = y.norm(dim=-1)
        zero = rn == 0
        bounds = torch.where(zero, limits["zero_reference_absolute_sqrt_n"]*math.sqrt(vocab),
                             limits["per_token_relative_l2"]*rn)
        ratios = dn/bounds
        failed_tokens += int((ratios > 1).sum()); zero_tokens += int(zero.sum())
        maximum_token_ratio = max(maximum_token_ratio, float(ratios.max()))
        relative_each.extend(None if z else float(d/v) for d, v, z in zip(dn, rn, zero))
        error_square += float(delta.square().sum()); reference_square += float(y.square().sum())
        old = delta.abs()/(elementwise["atol"]+elementwise["rtol"]*y.abs())
        old_exceedances += int((old > 1).sum())
        maximum_old_ratio = max(maximum_old_ratio, float(old.max()))
        maximum_absolute = max(maximum_absolute, float(delta.abs().max()))
    norm, error = math.sqrt(reference_square), math.sqrt(error_square)
    global_bound = (limits["logits_relative_l2"]*norm if norm else
                    limits["zero_reference_absolute_sqrt_n"]*math.sqrt(actual.numel()))
    finite_relatives = [v for v in relative_each if v is not None]
    return {"logits_relative_l2": error/norm if norm else None,
            "global_bound_ratio": error/global_bound, "maximum_token_bound_ratio": maximum_token_ratio,
            "per_token_relative_l2_max": max(finite_relatives, default=None),
            "per_token_relative_l2_each": relative_each, "failed_tokens": failed_tokens,
            "zero_reference_tokens": zero_tokens, "elements": actual.numel(),
            "max_absolute": maximum_absolute, "legacy_elementwise_bound_ratio": maximum_old_ratio,
            "legacy_elementwise_exceedances": old_exceedances, "metric_dtype": "float64",
            "passed": error <= global_bound and failed_tokens == 0}
def fp32_forward_errors(actual: Tensor, reference: Tensor, targets: Tensor) -> dict:
    settings = protocol()["audits"]; limits = settings["gpu_fp32_forward"]
    vectors = vector_errors(actual, reference, limits, settings["cpu_fp32"])
    ce = ce_errors(window_ce(actual, targets), window_ce(reference, targets), limits["mean_CE_abs"])
    return {"logits": vectors, "CE": ce, "passed": vectors["passed"] and ce["passed"]}
def audit_scope() -> dict:
    settings = protocol()["audits"]
    return {k: settings[k] for k in ("a1_scope", "a2_scope", "admission")}
def audit_cases() -> set[str]:
    scope = protocol()["audits"]["a1_scope"]
    return ({f"precision_stress_{n}" for n in scope["stress_windows"]} | {"prefix_CE", "caches"} |
            {f"effective_batch_{start}" for start in scope["effective_batch_starts"]})
def finite_evidence(value: Any) -> None:
    """No NaN/Inf may be reclassified as an advisory precision exceedance."""
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("Non-finite audit evidence")
    if isinstance(value, dict):
        for child in value.values(): finite_evidence(child)
    elif isinstance(value, (list, tuple)):
        for child in value: finite_evidence(child)
def component_outcome(name: str, value: dict) -> tuple[bool, bool]:
    """Return hard-check success and unchanged numerical-bound success."""
    finite_evidence(value)
    def flag(v):
        if not isinstance(v, bool): raise RuntimeError("Malformed audit boolean")
        return v
    if name.startswith("precision_stress_") and name in audit_cases():
        flags = [flag(value["fp64_native_vs_explicit"]["strict_passed"]),
                 flag(value["explicit32_vs_explicit64"]["passed"]),
                 flag(value["fp32_native"]["passed"]), flag(value["bf16_execution"]["passed"])]
        return True, all(flags)
    if name.startswith("effective_batch_") and name in audit_cases():
        return True, flag(value["gradients"]["passed"])
    if name == "prefix_CE":
        return True, flag(value["errors"]["passed"])
    if name == "caches":
        causal = []; numeric = []
        for case in ("fp64_native", "fp32_native", "bf16_eager", "bf16_execution"):
            row = value[case]; causal.extend((flag(row["causality_exact"]),flag(row["history_kv_unchanged"]),flag(row["repeat_exact"])))
            if set(row["cache"]) != {"token", "chunk"}:
                raise RuntimeError("Both cache forms are mandatory")
            numeric.extend(flag(row["cache"][mode]["passed"]) for mode in ("token", "chunk"))
        return all(causal), all(numeric)
    raise RuntimeError("Unknown Qstreams v2 audit component")
def verify_audit_receipt(path: Path, identity: dict | None = None) -> dict:
    receipt = read_json(path); recorded = receipt.get("identity", {})
    if recorded.get('audit_engine')!=engine_manifest()['sha256'] or recorded.get('execution_revision')!='V2':
        raise RuntimeError('Stale or missing v2 execution-engine identity')
    if (protocol()["audits"]["revision"] != "V2" or receipt.get("status") != "complete" or
        receipt.get("hard_checks_passed") is not True or recorded.get("audit_revision") != "V2" or
        recorded.get("source") != source_manifest()["sha256"] or recorded.get("protocol") != digest(protocol()) or
        recorded.get("scope") != audit_scope() or (identity is not None and recorded != identity) or
        set(receipt.get("checks", {})) != audit_cases()):
        raise RuntimeError("Incomplete, stale or hard-failed Qstreams v2 audit")
    selected = selected_cases(recorded['weights_kind'], recorded['checkpoint'])
    if recorded.get('selected_cases') != sorted(selected): raise RuntimeError('Audit tier mismatch')
    failures = []
    for name, entry in receipt["checks"].items():
        if name not in selected:
            if entry != {'status':'not_run'}: raise RuntimeError('Unselected component misrepresented')
            continue
        part = (path.parent/entry["file"]).resolve()
        if path.parent.resolve() not in part.parents or file_hash(part) != entry["sha256"]:
            raise RuntimeError("Qstreams v2 audit component evidence missing or changed")
        value = read_json(part)
        if value.get("identity") != recorded:
            raise RuntimeError("Qstreams v2 audit component identity mismatch")
        hard, numeric = component_outcome(name, value)
        expected = "passed" if numeric else "numerical_failure"
        if (not hard or value.get("hard_checks_passed") is not True or
            value.get("numerical_bounds_passed") is not numeric or value.get("status") != expected or
            entry.get("status") != expected):
            raise RuntimeError("Qstreams v2 component status misrepresents its measurements or hard checks")
        if not numeric: failures.append(name)
    if (receipt.get("numerical_failures") != sorted(failures) or
        receipt.get("numerical_status") != ("failed" if failures else "passed" if len(selected)==7 else "passed_measured")):
        raise RuntimeError("Qstreams v2 summary conceals or invents numerical failures")
    return receipt
def _run_numerical_audit(config: ModelConfig, variant: str, state: dict, runtime: RuntimeConfig,
                        data: AuditDataset, path: Path, *, weights_kind: str,
                        checkpoint_identity: dict, check: Callable[[], None], device: str = "cuda") -> dict:
    settings = protocol()["audits"]; scope = settings["a1_scope"]
    limits = settings["gpu_bf16"]; strict = settings["cpu_fp32"]; strict64 = settings["cpu_fp64"]
    if settings["revision"] != "V2" or runtime.precision != "bf16":
        raise RuntimeError("Qstreams v2 retains the frozen BF16 execution configuration")
    if (data.split != "dev" or data.context != config.context or data.targets != scope["CE_prefix_targets"] or
        len(data)*data.context != data.targets):
        raise ValueError("Qstreams v2 requires the fixed development prefix, never test data")
    selected = selected_cases(weights_kind, checkpoint_identity)
    identity = {"selected_cases":sorted(selected), "model_config":vars(config), "audit_engine": engine_manifest()["sha256"], "execution_revision": "V2", "checkpoint": checkpoint_identity, "source": source_manifest()["sha256"],
                "protocol": digest(protocol()), "audit_revision": "V2", "runtime": vars(runtime),
                "weights_kind": weights_kind, "variant": variant, "scope": audit_scope()}
    if path.exists():
        prior = read_json(path)
        if prior.get("identity") != identity:
            raise RuntimeError("Audit identity changed; preserve evidence in a new source-bound directory")
        if prior.get("status") == "complete": return verify_audit_receipt(path, identity)
        raise RuntimeError("Prior incomplete/failed Qstreams v2 audit is preserved; do not retry silently")
    receipt = {"status": "running", "identity": identity, "at": utc(),
               "limits": {k: settings[k] for k in ("gpu_bf16", "gpu_fp32_forward", "cpu_fp32", "cpu_fp64")},
               "checks": {k: {"status": "not_run"} for k in sorted(audit_cases())}}
    atomic_json(path, receipt); started = time.perf_counter(); configure_numerics(19, device)
    def record(name: str, value: dict, passed: bool) -> None:
        hard, numeric = component_outcome(name, value)
        # The old combined flag included causality. Ensure unchanged calculations
        # agree with the separate Qstreams v2 classification before admitting any result.
        if bool(passed) != bool(hard and numeric):
            raise RuntimeError("Qstreams v2 classification disagrees with original computed checks")
        state = "hard_failure" if not hard else "passed" if numeric else "numerical_failure"
        part = path.parent/(path.stem+"-parts")/(name+".json")
        result = {**value, "status": state, "identity": identity, "at": utc(),
                  "hard_checks_passed": hard, "numerical_bounds_passed": numeric}
        atomic_json(part, result)
        receipt["checks"][name] = {"status": state, "file": part.relative_to(path.parent).as_posix(),
                                   "sha256": file_hash(part)}
        atomic_json(path, receipt)
        print(f"Qstreams v2 {variant} {weights_kind}: {name} {state}", flush=True)
        if not hard: raise RuntimeError(f"Qstreams v2 hard audit failure: {name}; see {part}")
    def forward(precision: str, reference: bool, x: Tensor) -> Tensor:
        model = _model(config, variant, state, replace(runtime, compiled=False, precision=precision), device, reference)
        model.eval()
        with torch.no_grad(): logits = model(x, return_logits=True).logits.cpu()
        del model; _cleanup()
        return logits
    try:
        for count in scope["stress_windows"]:
            if f"precision_stress_{count}" not in selected: continue
            check(); x, y = _batch(data, 0, count, device); target = y.cpu()
            high = forward("fp64", True, x); native64 = forward("fp64", False, x)
            high_errors = tensor_errors(native64, high, **strict64)
            result = {"fp64_native_vs_explicit": high_errors}; passed = high_errors["strict_passed"]
            del native64
            reference = _model(config, variant, state, replace(runtime, compiled=False, precision="fp32"), device, True)
            refg, refce = _gradients(reference, x, y, 1, check); reference.eval()
            with torch.no_grad(): ref_logits = reference(x, return_logits=True).logits.cpu()
            del reference; _cleanup()
            explicit_errors = fp32_forward_errors(ref_logits, high, target)
            result["explicit32_vs_explicit64"] = explicit_errors; passed &= explicit_errors["passed"]
            for case in ("fp32_native", "bf16_execution"):
                native = case == "fp32_native"
                rt = replace(runtime, compiled=False, precision="fp32") if native else runtime
                model = _model(config, variant, state, rt, device)
                actual, ce = _gradients(model, x, y, 1, check); model.eval()
                with torch.no_grad(): logits = model(x, return_logits=True).logits.float().cpu()
                gradients = gradient_errors(actual, refg, limits, strict)
                if native:
                    to32 = fp32_forward_errors(logits, ref_logits, target)
                    to64 = fp32_forward_errors(logits, high, target)
                    ok = to32["passed"] and to64["passed"] and gradients["strict_passed"]
                    value = {"vs_explicit32": to32, "vs_explicit64": to64}
                else:
                    tensors = tensor_errors(logits, ref_logits, **strict)
                    ok = tensors["logits_relative_l2"] <= limits["logits_relative_l2"] and gradients["passed"]
                    value = {"logits": tensors}
                result[case] = {**value, "gradients": gradients, "CE_signed_diagnostic": ce-refce, "passed": ok}
                passed &= ok
                del model, actual, logits; _cleanup()
            record(f"precision_stress_{count}", result, passed)
            del high, refg, ref_logits, x, y, target; _cleanup()
        # A1's actual effective-batch backward checks are unchanged.
        for start in scope["effective_batch_starts"]:
            if f"effective_batch_{start}" not in selected: continue
            check(); x, y = _batch(data, start, scope["effective_batch"], device)
            ref = _model(config, variant, state, replace(runtime, compiled=False, precision="fp32"), device, True)
            refg, refce = _gradients(ref, x, y, 1, check); del ref; _cleanup()
            model = _model(config, variant, state, runtime, device)
            actual, ce = _gradients(model, x, y, runtime.micro_batch, check)
            errors = gradient_errors(actual, refg, limits, strict)
            record(f"effective_batch_{start}", {"gradients": errors, "CE_signed_diagnostic": ce-refce,
                   "reference_micro_batch": 1, "execution_micro_batch": runtime.micro_batch,
                   "unclipped": True, "original_chunked_recomputed_head": True}, errors["passed"])
            del model, actual, refg, x, y; _cleanup()
        ref = _model(config, variant, state, replace(runtime, compiled=False, precision="fp32"), device)
        reference_ce = _prefix(ref, data, runtime.micro_batch, check); del ref; _cleanup()
        model = _model(config, variant, state, runtime, device)
        actual_ce = _prefix(model, data, runtime.micro_batch, check)
        errors = ce_errors(actual_ce, reference_ce, limits["mean_CE_abs"])
        record("prefix_CE", {"errors": errors, "reference_CE_each_window": reference_ce.tolist(),
                              "execution_CE_each_window": actual_ce.tolist()}, errors["passed"])
        del model; _cleanup()
        x, y = _batch(data, 0, scope["cache_windows"], device); target = y.cpu()
        high = forward("fp64", True, x)
        fulls = {}; result = {}; passed = True
        for case in ("fp64_native", "fp32_native", "bf16_eager", "bf16_execution"):
            precision = "fp64" if case == "fp64_native" else "fp32" if case == "fp32_native" else "bf16"
            rt = replace(runtime, precision=precision, compiled=runtime.compiled if case == "bf16_execution" else False)
            model = _model(config, variant, state, rt, device); model.eval()
            with torch.no_grad():
                fulls[case] = model(x, return_logits=True).logits.cpu()
                changed = x.clone(); changed[:, x.shape[1]//2:] = (changed[:, x.shape[1]//2:]+131)%config.vocab
                future = model(changed, return_logits=True).logits[:, :x.shape[1]//2].cpu()
                exact = bool(torch.equal(future, fulls[case][:, :x.shape[1]//2]))
                repeated=model(x,return_logits=True).logits.cpu()
                repeat=bool(torch.equal(repeated,fulls[case])); del repeated
                first=model(x[:,:config.context//2],use_cache=True)
                before=[(c.main.key.clone(),c.main.value.clone()) for c in first.cache.layers]
                later=model(x[:,config.context//2:],cache=first.cache,use_cache=True)
                unchanged=all(torch.equal(k,a.main.key) and torch.equal(v,a.main.value) and
                              torch.equal(k,b.main.key[...,:k.shape[-2],:]) and torch.equal(v,b.main.value[...,:v.shape[-2],:])
                              for (k,v),a,b in zip(before,first.cache.layers,later.cache.layers))
                del first,later,before
                result[case] = {"causality_exact": exact, "history_kv_unchanged":unchanged,"repeat_exact":repeat,"cache": {}}
                passed &= exact and unchanged and repeat
                if case != "bf16_execution":
                    for name, parts in (("token", [1]*config.context), ("chunk", scope["cache_chunks"])):
                        values, cache = cached_logits(model, x, parts, check=check)
                        if precision == "fp64":
                            own = tensor_errors(values, fulls[case], **strict64)
                            explicit = tensor_errors(values, high, **strict64)
                            ok = own["strict_passed"] and explicit["strict_passed"]
                            value = {"vs_native_full": own, "vs_explicit_full": explicit}
                        elif precision == "fp32":
                            value = fp32_forward_errors(values, fulls[case], target); ok = value["passed"]
                        else:
                            tensors = tensor_errors(values, fulls[case], **strict)
                            ce = ce_errors(_window_ce(values, target), _window_ce(fulls[case], target), limits["mean_CE_abs"])
                            ok = tensors["logits_relative_l2"] <= limits["logits_relative_l2"] and ce["mean_CE_abs"] <= limits["mean_CE_abs"]
                            value = {"logits": tensors, "CE": ce}
                            fulls["cached_"+name] = values
                        result[case]["cache"][name] = {**value, "passed": ok, "kv_bytes": cache.nbytes}; passed &= ok
                        del values, cache
            del model, changed, future; _cleanup()
        for name in ("token", "chunk"):
            values, full = fulls["cached_"+name], fulls["bf16_execution"]
            tensors = tensor_errors(values, full, **strict)
            ce = ce_errors(_window_ce(values, target), _window_ce(full, target), limits["mean_CE_abs"])
            ok = tensors["logits_relative_l2"] <= limits["logits_relative_l2"] and ce["mean_CE_abs"] <= limits["mean_CE_abs"]
            result["bf16_execution"]["cache"][name] = {"logits": tensors, "CE": ce, "passed": ok}; passed &= ok
        record("caches", result, passed)
        failures = sorted(name for name, row in receipt["checks"].items() if row["status"] == "numerical_failure")
        receipt["interpretation"] = {"hard_status": "passed", "mixed_precision_status": "deviation_observed" if failures else "within_legacy_bounds",
            "legacy_numerical_status_retained": True, "gradient_error_is_training_harm_proof": False,
            "scope": "full7" if len(selected)==7 else "basic3; other four explicitly not_run"}
        receipt.update(status="complete", hard_checks_passed=True, numerical_failures=failures,
                       numerical_status="failed" if failures else "passed" if len(selected)==7 else "passed_measured",
                       finished_at=utc(), seconds=time.perf_counter()-started)
        atomic_json(path, receipt); return verify_audit_receipt(path, identity)
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                       finished_at=utc(), seconds=time.perf_counter()-started)
        atomic_json(path, receipt); raise
from .runtime import cached_logits, model_for as _model, cleanup as _cleanup, audit_session, engine_manifest
from .geometry import gradient_geometry
def run_numerical_audit(*args, **kwargs):
    with audit_session():
        return _run_numerical_audit(*args, **kwargs)


def selected_cases(weights_kind, checkpoint_identity):
    if weights_kind=='development': return audit_cases()
    if weights_kind!='final' or checkpoint_identity.get('seed') not in (1001,2002,3003):
        raise ValueError('Unrecognized audit weight stage or formal seed')
    return audit_cases() if checkpoint_identity['seed']==1001 else {'effective_batch_0','prefix_CE','caches'}
