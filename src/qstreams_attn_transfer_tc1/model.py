"""Physically remove only final branches absent from the main-readout loss.

Old source is imported unchanged as the initializer/reference. No old model,
checkpoint, queue or protocol is mutated. GPU qualification remains pending.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from qstreams_attn_transfer.config import QKV_SLOTS
from qstreams_attn_transfer_r4.model import MainReadoutJointFFNDecoder
from qstreams_attn_transfer_r5.model import IndependentFFNDecoder
from qstreams_v2_32.model import attend, rope
from qstreams_v2_32.types import Cache, KV, LayerCache
from .config import VERSION, gradient_contract, validate_choice


def _linear_from_retained_weight(weight):
    # Meta construction avoids random initialization, then the exact old slice
    # becomes an independently stored, contiguous parameter (also works on meta).
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                      device='meta', dtype=weight.dtype)
    layer.weight = nn.Parameter(weight.detach().clone().contiguous(), requires_grad=weight.requires_grad)
    return layer


class MainOnlyFFN(nn.Module):
    def __init__(self, old_ffn, *, joint: bool):
        super().__init__()
        self.width = old_ffn.width
        self.input_streams = 4 if joint else 1
        d = self.width
        self.read = old_ffn.read if joint else _linear_from_retained_weight(old_ffn.read.weight[:, :d])
        self.write = _linear_from_retained_weight(old_ffn.write.weight[:d])

    def forward(self, normalized_streams):
        if normalized_streams.shape[-2:] != (self.input_streams, self.width):
            raise ValueError('TC1 FFN requires its declared live input streams')
        z = F.gelu(self.read(normalized_streams.flatten(-2)), approximate='tanh')
        return self.write(z)


def _identity(model, old, family, mode):
    old.pop('readout_gradient_contract', None)
    old.pop('gradient_contract', None)
    old.update(version=VERSION, family=family, mode=mode)
    joint = family == 'JOINT_FFN'
    d, layers = model.config.width, model.config.layers
    old['ffn']['last_layer_override'] = {
        'input': 4*d if joint else d, 'hidden': d, 'output': d,
        'input_stream_slots': [0, 1, 2, 3] if joint else [0], 'output_stream_slots': [0],
        'initialization': 'exact retained slices of immutable R4/R5 initialization; no rescaling',
    }
    old['ffn']['all_layers_identical'] = False
    old['attention_outputs_include_final_layer'] = joint
    old['attention_output_projections_by_layer'] = [4]*(layers-1)+[4 if joint else 1]
    old['terminal_pruning'] = {
        'amendment': 'TC1', 'last_layer_only': True,
        'kind': 'joint_write_rows' if joint else 'independent_side_attention_and_whole_side_ffns',
        'physical_parameters_removed': True, 'no_zero_padding_or_dummy_parameters': True,
        'unchanged_math_main_output_and_retained_gradients': True,
        'actual_GPU_finite_precision_equivalence_pending': True,
        'no_claim_bitwise_equivalence_across_kernel_shapes': True,
        'trace_schema': 'explicit computed stream slots; final streams_after has only slot0',
    }
    old['gradient_contract'] = gradient_contract(model.config, family, mode)
    old['production_training_ready'] = False
    return old


class _TerminalRun:
    """The earlier layers use the old equations; the last produces only H0."""
    def _run(self, ids, past, use_cache, trace):
        offset = 0 if past is None else past.length
        positions = offset+torch.arange(ids.shape[1], device=ids.device)
        caches, traces = [], []
        c = self.config
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=self.runtime.precision == 'bf16'):
            h = torch.stack([self.embedding(ids)]*4, -2)
            for i, layer in enumerate(self.layers):
                before = h
                last = i == c.layers-1
                tensors = [F.linear(layer.attention_norm(h[..., slot, :]),
                                    layer.qkv.weight[j*c.width:(j+1)*c.width])
                           for j, slot in enumerate(QKV_SLOTS)]
                q, k, v = [t.reshape(*t.shape[:2], c.heads, c.width//c.heads).transpose(1, 2)
                           for t in tensors]
                q0, k0, v0 = q, k, v
                q, k = rope(q, positions, c.rope_theta), rope(k, positions, c.rope_theta)
                if past is not None:
                    prior = past.layers[i].main
                    k, v = torch.cat((prior.key, k), -2), torch.cat((prior.value, v), -2)
                a = attend(q, k, v, offset, reference=self.reference_attention).transpose(1, 2).flatten(-2)
                outputs = (layer.output, *layer.side_outputs)
                updates = torch.stack([m(a).to(h.dtype) for m in outputs], -2)
                attn_slots = list(range(len(outputs)))
                after = (h[..., :1, :] if last and not self._terminal_joint else h)+updates
                ffn_updates = layer.joint_ffn(layer.ffn_norm(after)).to(h.dtype)
                if last:
                    ffn_updates = ffn_updates.unsqueeze(-2)
                    h = after[..., :1, :]+ffn_updates
                    ffn_slots = [0]
                else:
                    h = after+ffn_updates
                    ffn_slots = [0, 1, 2, 3]
                if use_cache: caches.append(LayerCache(KV(k, v)))
                if trace:
                    traces.append({'q': q0, 'k': k0, 'v': v0, 'rotated_q': q, 'visible_k': k,
                        'streams_before': before, 'streams_after_attention': after, 'streams_after': h,
                        'attention_updates': updates, 'ffn_updates': ffn_updates, 'ffn_outputs': ffn_updates,
                        'attention_read_slots': QKV_SLOTS, 'side_writes_active': len(attn_slots) > 1,
                        'attention_output_slots': attn_slots, 'streams_after_attention_slots': attn_slots,
                        'ffn_output_slots': ffn_slots, 'streams_after_slots': ffn_slots,
                        'terminal_pruned': last})
            hidden = self.final_norm(h[..., 0, :])
        return hidden, Cache(caches, offset+ids.shape[1]) if use_cache else None, traces if trace else None


class PrunedJointFFNDecoder(_TerminalRun, MainReadoutJointFFNDecoder):
    def __init__(self, config, seed=19, runtime=None):
        super().__init__(config, seed, runtime)
        self._terminal_joint = True
        self.layers[-1].joint_ffn = MainOnlyFFN(self.layers[-1].joint_ffn, joint=True)

    def method_identity(self):
        return _identity(self, super().method_identity(), 'JOINT_FFN', 'qkv_o_bottleneck_main')


class PrunedIndependentFFNDecoder(_TerminalRun, IndependentFFNDecoder):
    def __init__(self, config, seed=19, runtime=None):
        super().__init__(config, seed, runtime, readout='main')
        self._terminal_joint = False
        self.layers[-1].joint_ffn = MainOnlyFFN(self.layers[-1].joint_ffn, joint=False)
        self.layers[-1].side_outputs = nn.ModuleList()

    def method_identity(self):
        return _identity(self, super().method_identity(), 'INDEPENDENT_FFN', 'qkv_o_independent_main')


def build_model(config, family, mode, seed=19, runtime=None):
    validate_choice(family, mode)
    cls = PrunedJointFFNDecoder if family == 'JOINT_FFN' else PrunedIndependentFFNDecoder
    return cls(config, seed, runtime)
