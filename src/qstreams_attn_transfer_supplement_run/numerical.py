"""Same-mode numerical checks, including both CE aggregates and every cache token."""
from __future__ import annotations

import copy
from dataclasses import replace
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_v2_32.numerical_helpers import gradient_errors, ce_errors, tensor_errors
from qstreams_v2_32.runtime import cached_logits
from qstreams_v2_32.training import rng_state, restore_rng
from .diagnostics import observational
from .state import finite_tree
from .plan import LIMITS


def verify_backend(receipt):
    training, inference = receipt['training'], receipt['inference']
    if any(r.get('compiled') is not False or r.get('deterministic') is not True or
           r.get('precision')!='bf16' or r.get('head_precision')!='fp32' for r in (training,inference)):
        raise RuntimeError('Actual backend precision/determinism policy mismatch')
    tr=training['operators']; modes=inference['operators']
    if (not any('flash_attention' in k and 'backward' not in k for k in tr) or
        not any('flash_attention_backward' in k for k in tr) or
        not any('flash_attention' in k for k in modes['prefill']) or
        not any('efficient_attention' in k for k in modes['cached_decode'])):
        raise RuntimeError('Frozen Flash training/prefill and efficient cached backend not observed')


@torch.no_grad()
def inference_backend_receipt(model: TransferDecoder, ids: torch.Tensor) -> dict:
    """Observe prefill and one genuine cached continuation, not a predicted backend name."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if ids.is_cuda: activities.append(torch.profiler.ProfilerActivity.CUDA)
    receipts = {}
    with observational(model):
        for mode in ('prefill', 'cached_decode'):
            cache = None
            if mode == 'cached_decode':
                cache = model(ids[:, :-1], use_cache=True).cache
            with torch.profiler.profile(activities=activities) as profiler:
                model(ids if cache is None else ids[:, -1:], cache=cache, use_cache=cache is not None)
                if ids.is_cuda: torch.cuda.synchronize()
            keys = sorted({x.key for x in profiler.key_averages()
                           if any(word in x.key.lower() for word in ('attention', 'flash', 'fmha', 'sdpa'))})
            if not keys: raise RuntimeError('Actual inference/cache backend could not be observed')
            receipts[mode] = keys
    return {'operators': receipts, 'mode': model._supplement_choice[1], 'family': model._supplement_choice[0],
            'precision': model.runtime.precision, 'head_precision': model.runtime.head_precision,
            'compiled': False, 'deterministic': torch.are_deterministic_algorithms_enabled()}


def _copy_model(model, *, precision=None, micro=1):
    from .catalog import construct
    family, mode, rank = model._supplement_choice
    rt = replace(model.runtime, precision=precision or model.runtime.precision, micro_batch=micro)
    other = construct(model.config, family, mode, model.seed, rt, rank).to(model.embedding.weight.device)
    other.load_state_dict(model.state_dict(), strict=True)
    return other


def _gradients(model: TransferDecoder, x: torch.Tensor, y: torch.Tensor,
               micro: int, check) -> dict:
    model.train(); model.zero_grad(set_to_none=True)
    for i in range(0, len(x), micro):
        check()
        (model.loss(x[i:i+micro], y[i:i+micro]).loss * micro / len(x)).backward()
    result = {}
    for name, p in model.named_parameters():
        if p.grad is None: raise RuntimeError(f'No gradient for {name}')
        finite_tree(p.grad); result[name] = p.grad.detach().cpu().clone()
    model.zero_grad(set_to_none=True)
    return result


def _ce(logits: torch.Tensor, target: torch.Tensor) -> float:
    return float(F.cross_entropy(logits.float().flatten(0, 1), target.flatten().cpu(), reduction='none').double().mean())


@torch.no_grad()
def _inference_checks(actual: TransferDecoder, reference: TransferDecoder, dev: object,
                      check) -> dict:
    device = actual.embedding.weight.device
    actual.eval(); reference.eval(); ces, refs, logits_rows = [], [], []
    for i in range(8):
        check()
        x0, y0 = dev.window(i)
        x = torch.tensor(np.asarray(x0, dtype=np.int64).copy(), device=device)[None]
        y = torch.tensor(np.asarray(y0, dtype=np.int64).copy())[None]
        a = actual(x, return_logits=True).logits.cpu()
        r = reference(x, return_logits=True).logits.cpu()
        logits_rows.append(tensor_errors(a, r, atol=1e-5, rtol=1e-4))
        ces.append(_ce(a, y)); refs.append(_ce(r, y))
    x0, y0 = dev.window(0)
    x = torch.tensor(np.asarray(x0, dtype=np.int64).copy(), device=device)[None]
    y = torch.tensor(np.asarray(y0, dtype=np.int64).copy())[None]
    full = actual(x, return_logits=True).logits.cpu()
    repeated = actual(x, return_logits=True).logits.cpu()
    if not torch.equal(full, repeated):
        raise RuntimeError('Nondeterministic repeated eager inference')
    changed = x.clone(); boundary = x.shape[1] // 2
    changed[:, boundary:] = (changed[:, boundary:] + 1) % actual.config.vocab
    other = actual(changed, return_logits=True).logits.cpu()
    if not torch.equal(full[:, :boundary], other[:, :boundary]):
        raise RuntimeError('Future tokens changed the causal prefix')
    cache_rows = {}
    length = x.shape[1]
    for name, parts in [('token', [1] * length), ('chunk', [min(128, length-i) for i in range(0, length, 128)])]:
        check(); cached, cache = cached_logits(actual, x, parts, check=check,
                                              head_chunk=actual.runtime.output_chunk)
        if cache.length != length or len(cache.layers) != actual.config.layers:
            raise RuntimeError('Cache history lost tokens/layers')
        errors = tensor_errors(cached, full, atol=1e-5, rtol=1e-4)
        ce = ce_errors(np.array([_ce(cached, y)]), np.array([_ce(full, y)]), LIMITS['ce'])
        cache_rows[name] = {'logits': errors, 'ce': ce, 'length': cache.length,
                            'passed': errors['logits_relative_l2'] <= LIMITS['logits_relative_l2'] and ce['passed']}
    ce = ce_errors(np.array(ces), np.array(refs), LIMITS['ce'])
    return {'reference': 'same-state eager fp32', 'ce': ce, 'logits_windows': logits_rows,
            'repeat_exact': True, 'causal_exact': True, 'caches': cache_rows,
            'passed': ce['passed'] and all(r['logits_relative_l2'] <= LIMITS['logits_relative_l2'] for r in logits_rows)
                      and all(r['passed'] for r in cache_rows.values())}


def audit(model: TransferDecoder, train_batch: tuple[torch.Tensor, torch.Tensor],
          dev: object, *, check=lambda: None) -> dict:
    """Private same-mode copies; original optimizer and gradients remain untouched."""
    saved_rng = rng_state(); started = time.perf_counter()
    try:
        actual = _copy_model(model, micro=model.runtime.micro_batch)
        reference = _copy_model(model, micro=1)
        x, y = train_batch
        a = _gradients(actual, x, y, model.runtime.micro_batch, check)
        r = _gradients(reference, x, y, 1, check)
        gradient = gradient_errors(a, r, LIMITS, {'atol': 1e-5, 'rtol': 1e-4})
        del a, r, reference
        reference = _copy_model(model, precision='fp32', micro=1)
        inference = _inference_checks(actual, reference, dev, check)
        result = {'family': model._supplement_choice[0], 'mode': model._supplement_choice[1],
            'gradient_reference': 'same-state eager same-precision micro1',
            'gradients': gradient, 'inference': inference, 'limits': LIMITS,
            'passed': gradient['passed'] and inference['passed'],
            'seconds': time.perf_counter()-started}
        return result
    finally:
        restore_rng(saved_rng)
