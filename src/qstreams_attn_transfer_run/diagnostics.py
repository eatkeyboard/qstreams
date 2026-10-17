"""Observe AT1's actual writes and factors without changing training state."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Any, Iterator
import numpy as np
import torch
from qstreams_v2_32.training import rng_state, restore_rng
from .state import finite_tree


@contextmanager
def observational(model: Any) -> Iterator[None]:
    saved_rng, training = rng_state(), model.training
    try:
        model.eval()
        yield
    finally:
        model.train(training)
        restore_rng(saved_rng)


def opening_snapshot(model: Any) -> dict:
    return {n: {'initial_norm': float(p.detach().double().norm()),
                'gradient_open': False, 'updated': False, 'first_A_zero': None,
                'initial': p.detach().cpu().clone()}
            for n, p in model.named_parameters()
            if '.output_lora.' in n or '.ffn_lora.' in n or '.side_outputs.' in n}


def observe_opening(model: Any, record: dict, completed_step: int) -> dict:
    for name, p in model.named_parameters():
        if name not in record: continue
        if p.grad is None:
            raise RuntimeError(f'Missing branch gradient: {name}')
        finite_tree(p.grad)
        row = record[name]
        nonzero = bool(torch.count_nonzero(p.grad))
        row['gradient_open'] |= nonzero
        row['updated'] |= not torch.equal(row['initial'], p.detach().cpu())
        if completed_step == 1 and name.endswith('.down_projection'):
            row['first_A_zero'] = not nonzero
    return record


def opening_report(record: dict, completed_step: int) -> dict:
    rows = {n: {k: v for k, v in r.items() if k != 'initial'} for n, r in record.items()}
    passed = completed_step >= 2 and all(r['gradient_open'] and r['updated'] and
        (r['first_A_zero'] is not False) for r in rows.values())
    return {'parameters': rows, 'completed_step': completed_step, 'passed': passed,
            'A_zero_on_first_backward_expected': True}


def _summary(tensor: torch.Tensor) -> dict:
    t = tensor.detach().double()
    finite_tree(t)
    return {'mean': float(t.mean()), 'std': float(t.std(unbiased=False)),
            'min': float(t.min()), 'max': float(t.max())}


@torch.no_grad()
def measure(model: Any, dataset: Any, *, windows: int = 8, check=lambda: None) -> dict:
    started = time.perf_counter(); rows = []
    device = model.embedding.weight.device
    if windows < 1 or len(dataset) < windows:
        raise ValueError('Fixed diagnostic windows unavailable')
    with observational(model):
        for window in range(windows):
            check()
            ids = torch.as_tensor(np.asarray(dataset.window(window)[0], dtype=np.int64).copy(), device=device)[None]
            # Hooks observe existing calls. No extra projection/FFN evaluations.
            observed, handles = {}, []
            for layer_index, layer in enumerate(model.layers):
                for name, module in [('attention_main', layer.output),
                    ('ffn_main', layer.ffns['0'].down),
                    *[(f'attention_delta_{i+1}', d) for i, d in enumerate(getattr(layer, 'output_lora', []))],
                    *[(f'ffn_delta_{i+1}', d) for i, d in enumerate(getattr(layer, 'ffn_lora', []))],
                    *[(f'attention_full_{i+1}', d) for i, d in enumerate(getattr(layer, 'side_outputs', []))]]:
                    key = (layer_index, name)
                    def hook(_module, _inputs, output, key=key):
                        observed.setdefault(key, []).append(output.detach().double().norm(dim=-1).mean().item())
                    handles.append(module.register_forward_hook(hook))
            try:
                out = model(ids, trace=True)
            finally:
                for handle in handles: handle.remove()
            layers = []
            for index, trace in enumerate(out.traces):
                h = trace['streams_before'].double()
                a = trace['streams_after_attention'].double()
                z = trace['streams_after'].double()
                finite_tree([h, a, z])
                rms = z.square().mean(-1).sqrt()
                norm = z.norm(dim=-1)
                valid = norm > 0
                cosine = (z / norm.clamp_min(1e-30)[..., None]) @ (z / norm.clamp_min(1e-30)[..., None]).transpose(-1, -2)
                controllers = {}
                for kind in ('attention_controller', 'ffn_controller'):
                    controllers[kind] = {k: {'summary': _summary(v),
                        'coordinate_mean': v.detach().double().mean((0, 1)).cpu().tolist()}
                        for k, v in trace[kind].items()}
                maps = {name: {'calls': len(values), 'mean_norm': float(np.mean(values))}
                        for (layer, name), values in observed.items() if layer == index}
                if maps['attention_main']['calls'] != 1 or maps['ffn_main']['calls'] != 1:
                    raise RuntimeError('Shared main map was unexpectedly recomputed')
                layers.append({'layer': index, 'stream_rms': rms.mean((0, 1)).cpu().tolist(),
                    'stream_cosine_mean': cosine.mean((0, 1)).cpu().tolist(),
                    'zero_norm_fraction': (~valid).double().mean((0, 1)).cpu().tolist(),
                    'attention_write_norm': trace['attention_updates'].double().norm(dim=-1).mean((0, 1)).cpu().tolist(),
                    'ffn_write_norm': trace['ffn_updates'].double().norm(dim=-1).mean((0, 1)).cpu().tolist(),
                    'controllers': controllers, 'output_maps': maps})
            rows.append({'dev_window': window, 'layers': layers})
            del out
    if device.type == 'cuda': torch.cuda.synchronize()
    return {'mode': model.attention_mode, 'family': str(model.variant), 'windows': rows,
            'execution': 'same eager model; no backward; RNG and training flag restored',
            'cosine_zero_norm_convention': 'zeros have numerical cosine zero, not evidence of orthogonality',
            'claim': 'descriptive stream/write/factor observations, not causal role identification',
            'seconds': time.perf_counter()-started}
