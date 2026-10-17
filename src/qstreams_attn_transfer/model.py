"""Isolated eager prototype. Production training/identity/qualification remain separate."""

import copy
import torch
from torch import nn
from torch.nn import functional as F

from qstreams_v2_32.config import ModelConfig, RuntimeConfig, namespace_seed
from qstreams_v2_32.model import Decoder, attend, rope
from qstreams_v2_32.types import KV
from .config import FIXED_READ_MODES, MULTI_OUTPUT_MODES, LORA_OUTPUT_MODES, LORA_FFN_MODES, LORA_MODES, LORA_RANK, QKV_SLOTS, VERSION, validate_choice
from .controllers import residual_write_only
from .lora import LowRankOutputDelta, LowRankLinearDelta


class TransferDecoder(Decoder):
    def __init__(self, config: ModelConfig, family: str = 'HC', mode: str = 'base',
                 seed: int = 19, runtime: RuntimeConfig | None = None, *,
                 lora_rank: int = LORA_RANK) -> None:
        validate_choice(family, mode)
        if mode in LORA_MODES and (type(lora_rank) is not int or not 1 <= lora_rank <= config.width):
            raise ValueError('LoRA rank must be an integer in [1, width]')
        runtime = runtime or RuntimeConfig()
        if runtime.compiled:
            raise ValueError('This CPU-prepared candidate has no qualified compiled execution path')
        self.attention_mode = mode
        self.lora_rank = lora_rank if mode in LORA_MODES else None
        super().__init__(config, family, seed, runtime)
        for layer in self.layers:
            if mode in FIXED_READ_MODES:
                layer.controllers[0] = residual_write_only(layer.controllers[0])
            if mode in MULTI_OUTPUT_MODES:
                layer.side_outputs = nn.ModuleList(copy.deepcopy(layer.output) for _ in range(3))
            if mode in LORA_OUTPUT_MODES:
                layer.output_lora = nn.ModuleList(LowRankOutputDelta(
                    config.width, lora_rank,
                    seed=namespace_seed(seed, f'layers.{layer.index}.output_lora.{j}.A'),
                    device=layer.output.weight.device, dtype=layer.output.weight.dtype)
                    for j in range(3))
            if mode in LORA_FFN_MODES:
                ffn = layer.ffns['0']
                layer.ffn_lora = nn.ModuleList(LowRankLinearDelta(
                    ffn.up.out_features, config.width, lora_rank,
                    seed=namespace_seed(seed, f'layers.{layer.index}.ffn_lora.{j}.down.A'),
                    device=ffn.up.weight.device, dtype=ffn.up.weight.dtype)
                    for j in range(3))

    def transfer_identity(self) -> dict[str, object]:
        return {'version': VERSION, 'family': str(self.variant),
                'attention_mode': self.attention_mode,
                'qkv_slots': list(QKV_SLOTS) if self.attention_mode in FIXED_READ_MODES else None,
                'merged_read': 'mean_of_normalized_slots' if self.attention_mode == 'merged' else None,
                'output_projections': 4 if self.attention_mode in MULTI_OUTPUT_MODES else 1,
                'effective_output_maps': 4 if self.attention_mode in (*MULTI_OUTPUT_MODES, *LORA_OUTPUT_MODES) else 1,
                'low_rank_branch_count': 3 if self.attention_mode in LORA_OUTPUT_MODES else 0,
                'output_parameterization': ('shared_plus_three_low_rank_deltas'
                    if self.attention_mode in LORA_OUTPUT_MODES else
                    'four_independent_full' if self.attention_mode in MULTI_OUTPUT_MODES else 'shared'),
                'lora_rank': self.lora_rank if self.attention_mode in LORA_OUTPUT_MODES else None,
                'lora_alpha': self.lora_rank if self.attention_mode in LORA_OUTPUT_MODES else None,
                'shared_output_trainable': True,
                'ffn_parameterization': ('shared_ffn_plus_three_low_rank_down_deltas'
                    if self.attention_mode in LORA_FFN_MODES else 'host_single_ffn'),
                'ffn_lora_rank': self.lora_rank if self.attention_mode in LORA_FFN_MODES else None,
                'ffn_lora_alpha': self.lora_rank if self.attention_mode in LORA_FFN_MODES else None,
                'ffn_low_rank_branch_count': 3 if self.attention_mode in LORA_FFN_MODES else 0,
                'ffn_lora_target': 'down_only' if self.attention_mode in LORA_FFN_MODES else None,
                'ffn_read': 'one_host_read_and_norm_shared_by_all_four_outputs',
                'shared_ffn_trainable': True,
                'post_write': 'host_unchanged', 'final_read': 'sum_all_four',
                'initialization_namespace': 'qstreams-v2.0',
                'production_training_ready': False}

    def _merged_attention(self, layer, reads, positions, past, offset):
        c = self.config
        # Match qkv's per-stream normalization before the fixed 1/3 merge.
        # GR's controller has already normalized reads; its attention_norm is Identity.
        shared = layer.attention_norm(reads[..., list(QKV_SLOTS), :]).mean(-2)
        tensors = [F.linear(shared, layer.qkv.weight[i*c.width:(i+1)*c.width])
                   for i in range(3)]
        q, k, v = [t.reshape(*t.shape[:2], c.heads, c.width // c.heads).transpose(1, 2)
                   for t in tensors]
        q0, k0, v0 = q, k, v
        q, k = rope(q, positions, c.rope_theta), rope(k, positions, c.rope_theta)
        if past is not None:
            k, v = torch.cat((past.key, k), -2), torch.cat((past.value, v), -2)
        a = attend(q, k, v, offset, reference=self.reference_attention).transpose(1, 2).flatten(-2)
        return a, KV(k, v), {'q': q0, 'k': k0, 'v': v0, 'rotated_q': q, 'visible_k': k}

    def _ffn_stream_outputs(self, layer, normalized_read):
        ffn = layer.ffns['0']
        hidden = F.gelu(ffn.up(normalized_read), approximate='tanh')
        main = ffn.down(hidden)
        return torch.stack([main, *(main + branch(hidden) for branch in layer.ffn_lora)], -2)

    def _generic_layer(self, layer, h, positions, past, offset, trace):
        if self.attention_mode == 'base':
            return super()._generic_layer(layer, h, positions, past, offset, trace)
        reads, res, write, ac = layer.controllers[0](h)
        if self.attention_mode == 'merged':
            a, kv, detail = self._merged_attention(layer, reads, positions, past, offset)
        else:
            # Output-only retains the host read; qkv variants select slots 1/2/3.
            role = self.attention_mode in FIXED_READ_MODES
            a, kv, detail = self._attention(layer, reads, positions, past, offset, role)
        out = layer.output(a).to(h.dtype)
        if self.attention_mode in MULTI_OUTPUT_MODES:
            projected = torch.stack([out, *(m(a).to(h.dtype) for m in layer.side_outputs)], -2)
        elif self.attention_mode in LORA_OUTPUT_MODES:
            projected = torch.stack([out, *(out + m(a).to(h.dtype) for m in layer.output_lora)], -2)
        else:
            projected = out[..., None, :].expand_as(h)
        updates = write[..., None] * projected
        after = res + updates
        read, res, write, fc = layer.controllers[1](after)
        normalized_read = layer.ffn_norm(read)
        if self.attention_mode in LORA_FFN_MODES:
            ffn_outputs = self._ffn_stream_outputs(layer, normalized_read).to(h.dtype)
        else:
            f = layer.ffns['0'](normalized_read).to(h.dtype)
            ffn_outputs = f[..., None, :].expand_as(h)
        fu = write[..., None] * ffn_outputs
        result = res + fu
        if trace:
            detail.update(streams_before=h, streams_after_attention=after, streams_after=result,
                          attention_updates=updates, ffn_updates=fu,
                          ffn_outputs=ffn_outputs,
                          attention_controller=ac, ffn_controller=fc, side_writes_active=True,
                          attention_read_slots=QKV_SLOTS if self.attention_mode in FIXED_READ_MODES else None,
                          attention_mode=self.attention_mode)
        return result, kv, detail
