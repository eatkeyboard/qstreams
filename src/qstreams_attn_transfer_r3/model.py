"""Four-stream MQKV attention and joint 4D->D->4D FFN, plain residual writes.

CPU prototype only. The production source/data/freeze/recovery adapter and GPU
qualification are deliberately separate from the running R1 queue.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from qstreams_attn_transfer.config import QKV_SLOTS
from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_v2_32.model import Decoder, RMSNorm, attend, rope
from qstreams_v2_32.types import Cache, KV, LayerCache
from .config import FAMILY, MODE, VERSION


class JointFFN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.read = nn.Linear(4*width, width, bias=False)
        self.write = nn.Linear(width, 4*width, bias=False)

    def forward(self, normalized_streams):
        if normalized_streams.shape[-2:] != (4, self.width):
            raise ValueError('Joint FFN requires four ordered D-wide streams')
        z = F.gelu(self.read(normalized_streams.flatten(-2)), approximate='tanh')
        return self.write(z).unflatten(-1, (4, self.width))


class JointLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.qkv = nn.Linear(config.width, 3*config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.side_outputs = nn.ModuleList(
            nn.Linear(config.width, config.width, bias=False) for _ in range(3))
        self.attention_norm = RMSNorm(config.width, config.norm_eps)
        self.ffn_norm = RMSNorm(config.width, config.norm_eps)
        self.joint_ffn = JointFFN(config.width)


class JointFFNDecoder(Decoder):
    """Reuse only the common LM head/loss/cache validation API, no host controller."""
    def __init__(self, config: ModelConfig, seed=19, runtime: RuntimeConfig | None = None):
        nn.Module.__init__(self)
        config.validate()
        runtime = runtime or RuntimeConfig()
        runtime.validate()
        if runtime.compiled:
            raise ValueError('Joint FFN has no qualified compiled path')
        self.config, self.seed, self.runtime = config, seed, runtime
        self.variant = FAMILY
        self.reference_attention = False
        self._compiled_hidden = self._compiled_inference = None
        self._compiled_shapes = set()
        # Constructor defaults are discarded; only private named RNG initializes
        # weights. Preserve the caller's CPU RNG, including with meta construction.
        with torch.random.fork_rng(devices=[]):
            self.embedding = nn.Embedding(config.vocab, config.width)
            self.layers = nn.ModuleList(JointLayer(config, i) for i in range(config.layers))
            self.final_norm = RMSNorm(config.width, config.norm_eps)
        self._initialize_joint()
        if runtime.precision == 'fp64':
            self.double()

    @torch.no_grad()
    def _initialize_joint(self):
        if self.embedding.weight.is_meta:
            return
        self.embedding.weight.copy_(self._random(self.embedding.weight.shape, 'embedding'))
        self.final_norm.weight.fill_(1)
        for i, layer in enumerate(self.layers):
            prefix = f'layers.{i}'
            layer.qkv.weight.copy_(self._random(layer.qkv.weight.shape, prefix+'.qkv'))
            layer.output.weight.copy_(self._random(layer.output.weight.shape, prefix+'.output', True))
            for side in layer.side_outputs:
                side.weight.copy_(layer.output.weight)
            layer.attention_norm.weight.fill_(1)
            layer.ffn_norm.weight.fill_(1)
            # Relative to D->4D->D: read fan-in is 4x, write fan-in is 1/4.
            # Fix these factors prospectively; they are not learned gates.
            layer.joint_ffn.read.weight.copy_(
                self._random(layer.joint_ffn.read.weight.shape, prefix+'.joint_ffn.read') / 2)
            layer.joint_ffn.write.weight.copy_(
                self._random(layer.joint_ffn.write.weight.shape, prefix+'.joint_ffn.write', True) * 2)

    def method_identity(self):
        return {'version': VERSION, 'family': FAMILY, 'mode': MODE,
                'streams': 4, 'qkv_slots': list(QKV_SLOTS),
                'attention_output_projections': 4, 'attention_outputs_include_final_layer': True,
                'attention_output_init': 'copy_shared_initial_weight_then_independent',
                'controllers': [], 'lora': False, 'residual': 'identity_plus_own_update',
                'ffn': {'input': 4*self.config.width, 'hidden': self.config.width,
                        'output': 4*self.config.width, 'activation': 'gelu_tanh',
                        'normalization': 'per_stream_rms_shared_D_gain_then_concat',
                        'source': 'same_after_attention_snapshot', 'stream_order': [0, 1, 2, 3],
                        'bias': False, 'read_init_std': self.config.init_std/2,
                        'write_init_std': 2*self.config.init_std/(2*self.config.layers)**.5,
                        'initialization_namespace': 'qstreams-v2.0/seed/layers.i.joint_ffn.read_or_write'},
                'final_read': 'sum_all_four_then_final_norm', 'production_training_ready': False}

    def _run(self, ids, past, use_cache, trace):
        offset = 0 if past is None else past.length
        positions = offset + torch.arange(ids.shape[1], device=ids.device)
        caches, traces = [], []
        c = self.config
        with torch.autocast(ids.device.type, dtype=torch.bfloat16,
                            enabled=self.runtime.precision == 'bf16'):
            h = torch.stack([self.embedding(ids)]*4, -2)
            for i, layer in enumerate(self.layers):
                before = h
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
                updates = torch.stack([m(a).to(h.dtype) for m in (layer.output, *layer.side_outputs)], -2)
                after = h + updates
                ffn_updates = layer.joint_ffn(layer.ffn_norm(after)).to(h.dtype)
                h = after + ffn_updates
                if use_cache:
                    caches.append(LayerCache(KV(k, v)))
                if trace:
                    traces.append({'q': q0, 'k': k0, 'v': v0, 'rotated_q': q, 'visible_k': k,
                                   'streams_before': before, 'streams_after_attention': after,
                                   'streams_after': h, 'attention_updates': updates,
                                   'ffn_updates': ffn_updates, 'ffn_outputs': ffn_updates,
                                   'attention_read_slots': QKV_SLOTS, 'side_writes_active': True})
            hidden = self.final_norm(h.sum(-2))
        return hidden, Cache(caches, offset+ids.shape[1]) if use_cache else None, traces if trace else None
