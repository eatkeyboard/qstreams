"""Eager, shared-recipe method adaptations. GPU qualification is still required."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from qstreams_attn_transfer.config import QKV_SLOTS
from qstreams_attn_transfer.lora import LowRankLinearDelta
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, namespace_seed
from qstreams_v2_32.model import Decoder, RMSNorm, attend, rope, statistics_dtype
from qstreams_v2_32.types import Cache, KV, LayerCache
from .config import BASELINES, FAMILIES, NEW_MODES, VERSION, validate_choice


class FullOutputFFNDecoder(TransferDecoder):
    """Complete four attention output matrices plus three FFN-down deltas."""

    def __init__(self, config: ModelConfig, family: str, mode: str, seed: int = 19,
                 runtime: RuntimeConfig | None = None, *, lora_rank: int = 16) -> None:
        if family not in FAMILIES or mode not in NEW_MODES:
            raise ValueError('Expected one of the six missing factorial conditions')
        if type(lora_rank) is not int or not 1 <= lora_rank <= config.width:
            raise ValueError('Invalid LoRA rank')
        parent_mode = 'qkv_o' if mode.startswith('qkv_') else 'o'
        super().__init__(config, family, parent_mode, seed, runtime)
        self.extension_mode = mode
        self.lora_rank = lora_rank
        for layer in self.layers:
            ffn = layer.ffns['0']
            layer.ffn_lora = nn.ModuleList(LowRankLinearDelta(
                ffn.up.out_features, config.width, lora_rank,
                seed=namespace_seed(seed, f'layers.{layer.index}.ffn_lora.{j}.down.A'),
                device=ffn.up.weight.device, dtype=ffn.up.weight.dtype) for j in range(3))

    def transfer_identity(self) -> dict[str, Any]:
        identity = super().transfer_identity()
        identity.update(version=VERSION, attention_mode=self.extension_mode,
                        ffn_parameterization='shared_ffn_plus_three_low_rank_down_deltas',
                        ffn_lora_rank=self.lora_rank, ffn_lora_alpha=self.lora_rank,
                        ffn_low_rank_branch_count=3, ffn_lora_target='down_only',
                        attention_lora_present=False, production_training_ready=False)
        return identity

    def _generic_layer(self, layer: nn.Module, h: Tensor, positions: Tensor,
                       past: KV | None, offset: int, trace: bool) -> tuple[Tensor, KV, dict]:
        reads, residual, write, ac = layer.controllers[0](h)
        role = self.extension_mode.startswith('qkv_')
        a, kv, detail = self._attention(layer, reads, positions, past, offset, role)
        outputs = torch.stack([m(a).to(h.dtype) for m in (layer.output, *layer.side_outputs)], -2)
        updates = write[..., None] * outputs
        after = residual + updates
        read, residual, write, fc = layer.controllers[1](after)
        ffn_outputs = self._ffn_stream_outputs(layer, layer.ffn_norm(read)).to(h.dtype)
        ffn_updates = write[..., None] * ffn_outputs
        result = residual + ffn_updates
        if trace:
            detail.update(streams_before=h, streams_after_attention=after, streams_after=result,
                          attention_updates=updates, ffn_updates=ffn_updates, ffn_outputs=ffn_outputs,
                          attention_controller=ac, ffn_controller=fc, side_writes_active=True,
                          attention_read_slots=QKV_SLOTS if role else None,
                          attention_mode=self.extension_mode)
        return result, kv, detail


class DepthRead(nn.Module):
    """Full AttnRes pseudo-query: normalized keys, raw values, no score scaling."""

    def __init__(self, width: int, eps: float, *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width, device=device, dtype=dtype))
        self.key_norm = RMSNorm(width, eps).to(device=device, dtype=dtype)

    def forward(self, history: list[Tensor]) -> tuple[Tensor, Tensor]:
        if not history:
            raise ValueError('AttnRes needs at least one source')
        with torch.autocast(history[0].device.type, enabled=False):
            dtype = statistics_dtype(history[0])
            values = torch.stack(history, -2).to(dtype)
            weights = (self.key_norm(values) * self.query.to(dtype)).sum(-1).softmax(-1)
            result = (weights[..., None] * values).sum(-2)
        return result.to(history[0].dtype), weights


def fixed_depth_sources(layer: int, stride: int) -> tuple[int, ...]:
    """Earlier zero-indexed anchors 0,s,2s,... from the pinned public code.

    The current layer is appended separately by the caller, so an anchor is
    visible only after it has completed. Even stride > depth retains layer 0.
    """
    if type(stride) is not int or stride < 1 or type(layer) is not int or layer < 0:
        raise ValueError('Positive integer stride and nonnegative layer required')
    return tuple(range(0, layer, stride))


def mix_depth_values(query: Tensor, keys: list[Tensor], values: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Per-head same-position depth attention; earlier values are already mixed."""
    if not keys or len(keys) != len(values) or any(
            item.shape != query.shape for item in (*keys, *values)):
        raise ValueError('Depth sources must align at the same token positions')
    with torch.autocast(query.device.type, enabled=False):
        dtype = statistics_dtype(query)
        k = torch.stack(keys, -2).to(dtype)
        v = torch.stack(values, -2).to(dtype)
        scores = (query.to(dtype).unsqueeze(-2) * k).sum(-1) / math.sqrt(query.shape[-1])
        weights = scores.softmax(-1)
        result = (weights.unsqueeze(-1) * v).sum(-2)
    return result.to(query.dtype), weights


class MethodDecoder(Decoder):
    """Original mechanisms adapted to AT1 MHA/GELU; no added factorial interventions."""

    def __init__(self, config: ModelConfig, family: str, seed: int = 19,
                 runtime: RuntimeConfig | None = None, *, depth_stride: int | None = None) -> None:
        if family not in BASELINES:
            raise ValueError('Unknown standalone method')
        runtime = runtime or RuntimeConfig()
        if runtime.compiled:
            raise ValueError('R2 has no qualified compiled execution')
        if family != 'DEPTH_ATTN' and depth_stride is not None:
            raise ValueError('Depth stride only belongs to Depth Attention')
        self.method_family = family
        self.depth_stride = depth_stride if depth_stride is not None else max(1, config.layers // 2)
        fixed_depth_sources(0, self.depth_stride)
        super().__init__(config, 'MUDD' if family == 'MUDD' else 'B', seed, runtime)
        if family == 'ATTNRES_FULL':
            device, dtype = self.embedding.weight.device, self.embedding.weight.dtype
            # Read 0 is the embedding alone. Omit its mathematically dead query/norm.
            self.depth_reads = nn.ModuleList(DepthRead(config.width, config.norm_eps,
                                                      device=device, dtype=dtype)
                                            for _ in range(2 * config.layers))

    def method_identity(self) -> dict[str, Any]:
        return {'version': VERSION, 'family': self.method_family, 'mode': 'baseline',
                'recipe': 'at1-16x256-mha-gelu-shared', 'factorial_interventions': False,
                'attnres': {'variant': 'full', 'source': 'embedding_and_raw_sublayer_outputs',
                            'query_init': 'zero', 'key_norm': 'affine_rms', 'value_norm': False,
                            'score_scale': 1, 'final_depth_read': True,
                            'singleton_read_parameters': False} if self.method_family == 'ATTNRES_FULL' else None,
                'depth_attention': {'variant': 'official_code_fixed_anchors', 'stride': self.depth_stride,
                                    'source_rule': 'prior_j_mod_stride_eq_zero', 'anchor_origin': 0,
                                    'official_repo_revision': '9d7496963c780ab8c15cf03f7b8424d4d54bcca3',
                                    'recent_window': 0, 'scores': 'same_position_rotated_q_dot_k_over_sqrt_head',
                                    'values': 'current_raw_and_prior_mixed', 'extra_qk_norm': False,
                                    'cache': 'current_k_and_mixed_v'} if self.method_family == 'DEPTH_ATTN' else None,
                'mudd': {'variant': 'existing_deep_narrow_pre_post_da_norm',
                         'ffn_width_reallocation': False} if self.method_family == 'MUDD' else None,
                'initialization_namespace': 'qstreams-v2.0', 'production_training_ready': False}

    def _run(self, ids: Tensor, past: Cache | None, use_cache: bool, trace: bool) -> tuple:
        if self.method_family == 'MUDD':
            return super()._run(ids, past, use_cache, trace)
        offset = 0 if past is None else past.length
        positions = offset + torch.arange(ids.shape[1], device=ids.device)
        caches, traces, depth_keys, depth_values = [], [], [], []
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=self.runtime.precision == 'bf16'):
            h = self.embedding(ids)
            history = [h]
            for i, layer in enumerate(self.layers):
                prior = None if past is None else past.layers[i].main
                if self.method_family == 'ATTNRES_FULL':
                    if i:
                        read, aw = self.depth_reads[2 * i - 1](history)
                    else:
                        read, aw = h, h.new_ones((*h.shape[:-1], 1))
                    a, kv, detail = self._attention(layer, read, positions, prior, offset, False)
                    raw_attention = layer.output(a).to(h.dtype)
                    history.append(raw_attention)
                    ffn_read, fw = self.depth_reads[2 * i](history)
                    raw_ffn = layer.ffns['0'](layer.ffn_norm(ffn_read)).to(h.dtype)
                    history.append(raw_ffn)
                    if trace:
                        detail.update(attnres_attention_weights=aw, attnres_ffn_weights=fw,
                                      raw_attention_output=raw_attention, raw_ffn_output=raw_ffn)
                else:
                    tensors = layer.qkv(layer.attention_norm(h)).chunk(3, -1)
                    q, k, v = [t.reshape(*t.shape[:2], self.config.heads,
                                        self.config.width // self.config.heads).transpose(1, 2)
                               for t in tensors]
                    q, k = rope(q, positions, self.config.rope_theta), rope(k, positions, self.config.rope_theta)
                    sources = fixed_depth_sources(i, self.depth_stride)
                    # Mix only the newly supplied token positions. Their source values
                    # have been computed by earlier layers in this same forward call.
                    mixed, weights = mix_depth_values(q, [*(depth_keys[j] for j in sources), k],
                                                      [*(depth_values[j] for j in sources), v])
                    depth_keys.append(k)
                    depth_values.append(mixed)
                    visible_k = k if prior is None else torch.cat((prior.key, k), -2)
                    visible_v = mixed if prior is None else torch.cat((prior.value, mixed), -2)
                    a = attend(q, visible_k, visible_v, offset, reference=self.reference_attention)
                    after = h + layer.output(a.transpose(1, 2).flatten(-2)).to(h.dtype)
                    h = after + layer.ffns['0'](layer.ffn_norm(after)).to(h.dtype)
                    kv = KV(visible_k, visible_v)
                    detail = {'depth_sources': (*sources, i), 'depth_weights': weights,
                              'raw_v': v, 'mixed_v': mixed, 'current_k': k, 'rotated_q': q,
                              'streams_after': h[..., None, :]} if trace else {}
                if use_cache:
                    caches.append(LayerCache(kv))
                if trace:
                    traces.append(detail)
            if self.method_family == 'ATTNRES_FULL':
                h, final_weights = self.depth_reads[-1](history)
                if trace:
                    traces[-1]['attnres_final_weights'] = final_weights
            h = self.final_norm(h)
        return h, Cache(caches, offset + ids.shape[1]) if use_cache else None, traces if trace else None


def build_model(config: ModelConfig, family: str, mode: str, seed: int = 19,
                runtime: RuntimeConfig | None = None, *, lora_rank: int = 16,
                depth_stride: int | None = None) -> Decoder:
    """Build only a prototype; this is not a deployment/qualification entry point."""
    validate_choice(family, mode)
    if depth_stride is not None and family != 'DEPTH_ATTN':
        raise ValueError('Depth stride does not belong to this condition')
    if family in BASELINES:
        return MethodDecoder(config, family, seed, runtime, depth_stride=depth_stride)
    if mode in NEW_MODES:
        return FullOutputFFNDecoder(config, family, mode, seed, runtime, lora_rank=lora_rank)
    return TransferDecoder(config, family, mode, seed, runtime, lora_rank=lora_rank)
