"""Descriptive activation/gradient/routing observations; no optimizer updates.

The frozen decoder runs unchanged on a private eager copy. Small same-token
mixing matrices are retained; full activations and gradients are not serialized.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
import math
from pathlib import Path
import time
import types

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qstreams_v2_32.artifacts import atomic_json, source_manifest
from qstreams_v2_32.config import digest
from qstreams_v2_32.controllers import rms
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import rng_state, restore_rng


VERSION = 'qstreams-v2-32-depth-1'
FROZEN_SOURCE = '8292efbd42198e283a29fe62daa82acc8af4976278abd852f9952357d79aff02'


@dataclass(frozen=True)
class DepthSpec:
    windows: tuple[int, ...] = tuple(range(8))
    token_positions: tuple[int, ...] = (0, 63, 127, 255, 511, 767, 895, 1023)
    quantiles: tuple[float, ...] = (0., .01, .1, .5, .9, .99, 1.)
    boundary: float = .05

    def validate(self, context):
        if not self.windows or len(set(self.windows)) != len(self.windows):
            raise ValueError('Unique nonempty fixed dev windows required')
        if any(w < 0 or w > 7 for w in self.windows):
            raise ValueError('Only preregistered dev windows 0-7 may be read')
        if (not self.token_positions or len(set(self.token_positions)) != len(self.token_positions)
                or any(p < 0 or p >= context for p in self.token_positions)):
            raise ValueError('Fixed token positions must lie inside the context')
        if self.quantiles != (0., .01, .1, .5, .9, .99, 1.) or self.boundary != .05:
            raise ValueError('Fixed descriptive quantiles and boundary required')


def work(x):
    y = x.detach().to(torch.float64 if x.dtype == torch.float64 else torch.float32)
    if not bool(torch.isfinite(y).all()):
        raise FloatingPointError('Nonfinite depth diagnostic input')
    return y


def as_streams(x):
    if x.ndim == 3:
        return x.unsqueeze(-2)
    if x.ndim != 4:
        raise ValueError('Expected batch/token/[stream]/width tensor')
    return x


def scales(x):
    y = as_streams(work(x))
    token_l2 = y.norm(dim=-1)
    return {
        'shape': list(y.shape),
        'rms_per_stream': y.square().mean((0, 1, 3)).sqrt().cpu().tolist(),
        'mean_token_l2_per_stream': token_l2.mean((0, 1)).cpu().tolist(),
        'max_token_l2_per_stream': token_l2.amax((0, 1)).cpu().tolist(),
        'l2_total': float(y.norm()),
        'zero_fraction_per_stream': (y == 0).to(y.dtype).mean((0, 1, 3)).cpu().tolist(),
    }


def safe_ratio(a, b):
    # Preserve exact zeros rather than manufacturing finite logarithms/ratios.
    return a / b if b else None


def gate_stats(value, spec, upper):
    x = as_streams(value) if value.ndim == 4 else value.unsqueeze(-1)
    x = work(x)
    if x.ndim != 4:
        raise ValueError('Gate axes must be batch/token/stream/[channel]')
    # Quantiles pool tokens and channels WITHIN one stream. Dynamic std is
    # measured over tokens at a fixed coordinate, so static channel differences
    # do not masquerade as token-dependent gating.
    flat = x.permute(2, 0, 1, 3).flatten(1)
    coordinate_std = x.flatten(0, 1).std(0, unbiased=False)
    q = torch.tensor(spec.quantiles, dtype=x.dtype, device=x.device)
    return {
        'range': [0., upper], 'quantile_levels': list(spec.quantiles),
        'mean_per_stream': flat.mean(-1).cpu().tolist(),
        'quantiles_per_stream': torch.quantile(flat, q, dim=1).T.cpu().tolist(),
        'mean_coordinate_token_std_per_stream': coordinate_std.mean(-1).cpu().tolist(),
        'token_mean_std_per_stream': x.mean(-1).flatten(0, 1).std(0, unbiased=False).cpu().tolist(),
        'below_boundary_per_stream': (flat < spec.boundary).to(x.dtype).mean(-1).cpu().tolist(),
        'above_boundary_per_stream': (flat > upper-spec.boundary).to(x.dtype).mean(-1).cpu().tolist(),
    }


class MixingChain:
    """M[t] @ previous_chain[t], independent for every fixed token.

    Frobenius rescaling prevents overflow. Singular values refer ONLY to the
    explicit, observed residual branch, not the input-dependent full Jacobian.
    """
    def __init__(self, positions):
        self.positions = list(positions)
        self.normalized = torch.eye(4, dtype=torch.float64).expand(len(positions), 4, 4).clone()
        self.log_scale = torch.zeros(len(positions), dtype=torch.float64)
        self.zero = torch.zeros(len(positions), dtype=torch.bool)

    def add(self, matrices):
        m = matrices.detach().to(device='cpu', dtype=torch.float64)
        if m.shape != self.normalized.shape or not bool(torch.isfinite(m).all()):
            raise ValueError('Invalid same-token 4x4 residual matrices')
        product = m @ self.normalized
        norm = product.flatten(1).norm(dim=1)
        self.zero |= norm == 0
        denominator = torch.where(norm == 0, torch.ones_like(norm), norm)
        self.normalized = product / denominator[:, None, None]
        self.log_scale += denominator.log()
        singular = torch.linalg.svdvals(self.normalized)
        log10 = []
        for i in range(len(m)):
            log10.append([None if self.zero[i] or s == 0 else
                          (self.log_scale[i].item() + math.log(s.item())) / math.log(10.)
                          for s in singular[i]])
        return {
            'positions': self.positions,
            'matrix_row_destination_column_source': m.tolist(),
            'prefix_log10_singular_values': log10,
            'prefix_is_zero': self.zero.tolist(),
            'prefix_condition_number': [None if self.zero[i] or singular[i, -1] == 0
                                        else float(singular[i, 0] / singular[i, -1])
                                        for i in range(len(m))],
        }


class Observer:
    """Hooks/read-only method wrappers installed only on a private model copy."""
    def __init__(self, model, spec):
        self.model, self.spec = model, spec
        self.states, self.controllers = {}, {}
        self.handles, self.saved_methods = [], {}
        self.embedding = None
        self.chain = MixingChain(spec.token_positions)

    def _embedding(self, module, args, output):
        self.embedding = output.requires_grad_(True)
        return self.embedding

    def _controller(self, layer, sublayer, controller, args, output):
        h = args[0]
        read, residual, write, values = output
        with torch.no_grad():
            if self.model.spec.family == 'gr':
                normalized = rms(h, controller.eps) * controller.norm_gain
                contribution = values['read'] * normalized / controller.n
            else:
                contribution = values['read'][..., None] * h
            x, total = work(contribution), work(read)
            denom = x.norm(dim=-1).sum(-1)
            cancel = torch.where(denom > 0, total.norm(dim=-1) / denom, torch.zeros_like(denom))
            row = {
                'read_contribution': scales(contribution),
                'read_sum': scales(read),
                'mean_sum_norm_over_sum_contribution_norms': float(cancel.mean()),
                'zero_contribution_tokens': int((denom == 0).sum()),
                'residual_remapping_change': scales(residual - h),
            }
            if 'mix' in values:
                row['residual_chain'] = self.chain.add(values['mix'][0, self.spec.token_positions, :, :])
            if self.model.spec.family == 'gr':
                row['read_gates'] = gate_stats(values['read'], self.spec, 1.)
                row['write_gates'] = gate_stats(write, self.spec, 2.)
            self.controllers[layer, sublayer] = row

    def __enter__(self):
        self.handles.append(self.model.embedding.register_forward_hook(self._embedding))
        if self.model.spec.family == 'single':
            for i, layer in enumerate(self.model.layers):
                def before(module, args, index=i):
                    self.states[index, 'before'] = args[0]
                    if index:
                        self.states[index-1, 'after'] = args[0]
                def middle(module, args, index=i):
                    self.states[index, 'after_attention'] = args[0]
                self.handles += [layer.attention_norm.register_forward_pre_hook(before),
                                 layer.ffn_norm.register_forward_pre_hook(middle)]
            def final(module, args):
                self.states[len(self.model.layers)-1, 'after'] = args[0]
            self.handles.append(self.model.final_norm.register_forward_pre_hook(final))
        else:
            name = ('_role_layer' if self.model.spec.family == 'role' else
                    '_mudd_layer' if self.model.spec.family == 'mudd' else '_generic_layer')
            original = getattr(self.model, name)
            self.saved_methods[name] = (name in self.model.__dict__, original)
            def wrapped(_model, layer, h, *args, **kwargs):
                output = original(layer, h, *args, **kwargs)
                self.states[layer.index, 'before'] = h
                if self.model.spec.family != 'mudd':
                    self.states[layer.index, 'after_attention'] = output[-1]['streams_after_attention']
                self.states[layer.index, 'after'] = output[0]
                return output
            setattr(self.model, name, types.MethodType(wrapped, self.model))
            if self.model.spec.family == 'mudd':
                # Its exported after_attention is an unused display view;
                # differentiate the actual input to FFN Norm instead.
                for i, layer in enumerate(self.model.layers):
                    def middle(module, args, index=i):
                        self.states[index, 'after_attention'] = args[0]
                    self.handles.append(layer.ffn_norm.register_forward_pre_hook(middle))
        for i, layer in enumerate(self.model.layers):
            for j, controller in enumerate(layer.controllers):
                def hook(module, args, output, layer_index=i, sub_index=j):
                    self._controller(layer_index, sub_index, module, args, output)
                self.handles.append(controller.register_forward_hook(hook))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        for name, (was_instance_attribute, method) in self.saved_methods.items():
            if was_instance_attribute:
                setattr(self.model, name, method)
            else:
                delattr(self.model, name)
        self.saved_methods.clear()


def head_ce(model, hidden, targets):
    h, y = hidden.flatten(0, 1), targets.flatten()
    def chunk(a, b):
        return F.cross_entropy(model.output_head(a), b, reduction='sum')
    losses = [checkpoint(chunk, h[start:start+model.runtime.output_chunk],
                         y[start:start+model.runtime.output_chunk], use_reentrant=False)
              for start in range(0, y.numel(), model.runtime.output_chunk)]
    return torch.stack(losses).sum() / y.numel()


def canonical(model, x):
    # MUDD internal Q/K/V/R; exports main/Q/K/V. A final R-only or FFN state
    # has one stream. Reorder AFTER differentiation, not via an unused view.
    y = as_streams(x)
    return y[..., [3, 0, 1, 2], :] if model.spec.family == 'mudd' and y.shape[-2] == 4 else y


def observe_window(model, ids, targets, spec):
    with Observer(model, spec) as observer:
        output = model(ids, trace=True)
        ce = head_ce(model, output.hidden, targets)
        if not bool(torch.isfinite(ce)):
            raise FloatingPointError('Nonfinite diagnostic CE')
        unique = list({id(x): x for x in [observer.embedding, *observer.states.values()]}.values())
        gradients = torch.autograd.grad(ce, unique, allow_unused=True)
        gradient_map = dict(zip(map(id, unique), gradients))
        layers = []
        for index, trace in enumerate(output.traces):
            states = {}
            for point in ('before', 'after_attention', 'after'):
                tensor = observer.states[index, point]
                grad = gradient_map[id(tensor)]
                if grad is None:
                    raise RuntimeError(f'Observer attached to unused state: {index}/{point}')
                activation = scales(canonical(model, tensor))
                gradient = scales(canonical(model, grad))
                states[point] = {'activation': activation, 'gradient': gradient,
                    'activation_rms_times_gradient_rms_per_stream': [a*g for a,g in
                        zip(activation['rms_per_stream'], gradient['rms_per_stream'])]}
            row = {'layer': index, 'states': states,
                   'backward_l2_gain_before_over_after': safe_ratio(
                       states['before']['gradient']['l2_total'], states['after']['gradient']['l2_total']),
                   'attention_injection': scales(trace['attention_updates']),
                   'ffn_injection': scales(trace['ffn_updates']),
                   'side_writes_active': trace['side_writes_active']}
            # A role-preserving total change includes residual remapping as
            # well as the explicit sublayer injection. MUDD changes the number
            # or meaning of streams at its aggregation boundary; mark N/A.
            for label, left, right in (('attention_total_change', 'before', 'after_attention'),
                                       ('ffn_total_change', 'after_attention', 'after')):
                a, b = observer.states[index, left], observer.states[index, right]
                row[label] = scales(canonical(model, b-a)) if a.shape == b.shape and model.spec.family != 'mudd' else None
            for j, name in enumerate(('attention_controller', 'ffn_controller')):
                if (index, j) in observer.controllers:
                    row[name] = observer.controllers[index, j]
            if model.spec.family == 'role' and trace['side_writes_active']:
                private = trace['ffn_outputs'][..., 1:, :]
                broadcast = trace['ffn_updates'][..., 1:, :] - private
                a, b = work(private), work(broadcast)
                row['side_ffn'] = {'private': scales(private), 'main_broadcast': scales(broadcast),
                    'mean_cosine_private_broadcast': F.cosine_similarity(a, b, dim=-1, eps=1e-20).mean((0, 1)).cpu().tolist(),
                    'zero_private_tokens_per_role': (a.norm(dim=-1) == 0).sum((0, 1)).cpu().tolist(),
                    'zero_broadcast_tokens_per_role': (b.norm(dim=-1) == 0).sum((0, 1)).cpu().tolist()}
            if 'broadcast_gates' in trace:
                row['broadcast_gates'] = gate_stats(trace['broadcast_gates'], spec, 2.)
            layers.append(row)
        eg = gradient_map[id(observer.embedding)]
        return {'ce_mean_nat_per_token': float(ce.detach()), 'targets': targets.numel(),
                'embedding_gradient': scales(eg), 'layers': layers}


@contextmanager
def isolated_copy(source):
    state = rng_state()
    try:
        runtime = replace(source.runtime, compiled=False, micro_batch=1)
        model = Decoder(source.config, str(source.variant), source.seed, runtime)
        model.to(device=source.embedding.weight.device, dtype=source.embedding.weight.dtype)
        model.load_state_dict(source.state_dict(), strict=True)
        model.reference_attention = source.reference_attention
        model.gate_mode = source.gate_mode
        model.gate_constants = None if source.gate_constants is None else source.gate_constants.detach().clone()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with torch.enable_grad():
            yield model
    finally:
        restore_rng(state)


def collect_depth(source, data, path=None, *, fraction, snapshot_kind,
                  spec=DepthSpec(), check=lambda: None, expected_source=FROZEN_SOURCE):
    """No checkpoints/data files opened here; caller supplies the authorized dev reader.

    Source parameters, accumulated gradients, optimizer and RNG remain untouched.
    The callback is not installed in a running training worker by this module.
    """
    spec.validate(source.config.context)
    if getattr(data, 'split', None) != 'dev':
        raise ValueError('Depth diagnostics require an explicitly labelled dev reader')
    if snapshot_kind not in ('formal_training', 'selected_development', 'cpu_fixture'):
        raise ValueError('Explicit snapshot provenance required')
    if fraction not in (0., .1, .5, 1.):
        raise ValueError('Unexpected diagnostic training fraction')
    manifest = source_manifest()
    if manifest['sha256'] != expected_source:
        raise RuntimeError('Base scientific source identity changed')
    device = source.embedding.weight.device
    check()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    rows = []
    with isolated_copy(source) as model:
        for window in spec.windows:
            check()
            x, y = data.window(window)
            ids = torch.as_tensor(np.asarray(x, dtype=np.int64), device=device)[None]
            targets = torch.as_tensor(np.asarray(y, dtype=np.int64), device=device)[None]
            if ids.shape != (1, source.config.context) or targets.shape != ids.shape:
                raise ValueError('Fixed full-context dev window required')
            row = observe_window(model, ids, targets, spec)
            rows.append({'dev_window': window, **row})
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError('Diagnostic generated parameter gradients')
    check()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    from .evidence import addon_manifest
    addon = addon_manifest()
    result = {
        'version': VERSION, 'status': 'complete', 'source_sha256': manifest['sha256'],
        'addon_sha256': addon['sha256'],
        'spec': asdict(spec), 'spec_sha256': digest(asdict(spec)),
        'variant': str(source.variant), 'seed': source.seed, 'layers': source.config.layers,
        'fraction': fraction, 'snapshot_kind': snapshot_kind,
        'execution': 'private eager copy, same body/head precision, batch1, output-head recomputation',
        'body_precision': source.runtime.precision,
        'head_precision': 'fp64' if source.runtime.precision == 'fp64' else 'fp32',
        'configured_head_precision': source.runtime.head_precision,
        'reference_attention': source.reference_attention,
        'loss': 'full-window mean CE; activation derivatives, no clipping or optimizer update',
        'stream_order': ['main', 'Q', 'K', 'V'] if source.spec.family in ('role', 'mudd') else
                        ['single'] if source.spec.family == 'single' else ['stream0', 'stream1', 'stream2', 'stream3'],
        'interpretation': 'Observed loss-gradient flow and explicit residual routing only; not full Jacobian norms or causal proof.',
        'matrix_chain': 'Actual same-token matrices, attention then FFN, destination-row/source-column; controller derivatives excluded.',
        'windows': rows, 'seconds': time.perf_counter()-start,
        'new_numerical_thresholds': None, 'parameter_updates': False,
    }
    if path is not None:
        atomic_json(Path(path), result)
    return result
