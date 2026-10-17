"""New CPU controls; old models, initialization sources and queues are untouched."""
from __future__ import annotations

import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from qstreams_attn_transfer_r3.model import JointFFN, JointFFNDecoder
from qstreams_attn_transfer_r4.model import MainReadoutJointFFNDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, spec
from qstreams_v2_32.model import Decoder, FFN, RMSNorm
from .config import INDEPENDENT, SINGLE, VERSION, gradient_contract, validate_choice


class FourIndependentFFN(JointFFN):
    """Four D->D->D FFNs. Packed weights preserve the R3 block layout only."""
    def forward(self, normalized_streams: Tensor) -> Tensor:
        d = self.width
        if normalized_streams.shape[-2:] != (4, d):
            raise ValueError('Independent FFNs require four ordered D-wide streams')
        outputs = []
        for slot in range(4):
            z = F.gelu(F.linear(normalized_streams[..., slot, :],
                                self.read.weight[:, slot*d:(slot+1)*d]), approximate='tanh')
            outputs.append(F.linear(z, self.write.weight[slot*d:(slot+1)*d]))
        return torch.stack(outputs, -2)


class IndependentLayer(nn.Module):
    def __init__(self, config: ModelConfig, index: int):
        super().__init__()
        self.index = index
        self.qkv = nn.Linear(config.width, 3*config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.side_outputs = nn.ModuleList(nn.Linear(config.width, config.width, bias=False) for _ in range(3))
        self.attention_norm = RMSNorm(config.width, config.norm_eps)
        self.ffn_norm = RMSNorm(config.width, config.norm_eps)
        # The legacy attribute name permits the exact R3/R4 attention/residual loops.
        # Its class/identity explicitly declares independent, not joint, computation.
        self.joint_ffn = FourIndependentFFN(config.width)


class IndependentFFNDecoder(JointFFNDecoder):
    def __init__(self, config: ModelConfig, seed: int = 19,
                 runtime: RuntimeConfig | None = None, *, readout: str = 'sum'):
        nn.Module.__init__(self)
        if readout not in ('sum', 'main'):
            raise ValueError('Readout must be sum or main')
        config.validate()
        runtime = runtime or RuntimeConfig()
        runtime.validate()
        if runtime.compiled:
            raise ValueError('R5 has no qualified compiled path')
        self.config, self.seed, self.runtime, self.readout = config, seed, runtime, readout
        self.variant = INDEPENDENT
        self.reference_attention = False
        self._compiled_hidden = self._compiled_inference = None
        self._compiled_shapes = set()
        with torch.random.fork_rng(devices=[]):
            self.embedding = nn.Embedding(config.vocab, config.width)
            self.layers = nn.ModuleList(IndependentLayer(config, i) for i in range(config.layers))
            self.final_norm = RMSNorm(config.width, config.norm_eps)
        self._initialize_joint()
        if not self.embedding.weight.is_meta:
            # R3's read has 4D fan-in and std .01; each independent read has D
            # fan-in and std .02. Pair the underlying draws, fix this rule a priori.
            with torch.no_grad():
                for layer in self.layers: layer.joint_ffn.read.weight.mul_(2)
        if runtime.precision == 'fp64': self.double()

    def method_identity(self) -> dict:
        mode = 'qkv_o_independent' + ('_main' if self.readout == 'main' else '')
        identity = super().method_identity()
        identity.update(version=VERSION, family=INDEPENDENT, mode=mode,
                        final_read='stream_zero_then_final_norm' if self.readout == 'main'
                        else 'sum_all_four_then_final_norm')
        identity['ffn'] = {
            'type': 'four_independent_D_to_D_to_D', 'branches': 4,
            'input_per_branch': self.config.width, 'hidden_per_branch': self.config.width,
            'output_per_branch': self.config.width, 'cross_stream_ffn_read': False,
            'source': 'same_after_attention_snapshot', 'activation': 'gelu_tanh',
            'normalization': 'per_stream_rms_shared_D_gain', 'stream_order': [0, 1, 2, 3],
            'bias': False, 'read_init_std': self.config.init_std,
            'write_init_std': 2*self.config.init_std/math.sqrt(2*self.config.layers),
            'initialization': 'R3 FFN raw block draws paired; read x2 for D fan-in; write identical',
            'packed_storage_is_not_cross_stream_mixing': True,
        }
        identity['gradient_contract'] = gradient_contract(self.config, INDEPENDENT, mode)
        return identity

    def _run(self, ids, past, use_cache, trace):
        loop = MainReadoutJointFFNDecoder._run if self.readout == 'main' else JointFFNDecoder._run
        return loop(self, ids, past, use_cache, trace)


class MatchedSingleLayer(nn.Module):
    def __init__(self, config: ModelConfig, index: int):
        super().__init__()
        self.index = index
        self.qkv = nn.Linear(config.width, 3*config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.attention_norm = RMSNorm(config.width, config.norm_eps)
        self.ffn_norm = RMSNorm(config.width, config.norm_eps)
        # All layers, including the last, must use 5.5D; old B_FULL does not.
        self.ffns = nn.ModuleDict({'0': FFN(config.width, 11*config.width//2)})


class MatchedSingleDecoder(Decoder):
    def __init__(self, config: ModelConfig, seed: int = 19, runtime: RuntimeConfig | None = None):
        nn.Module.__init__(self)
        config.validate()
        runtime = runtime or RuntimeConfig()
        runtime.validate()
        if runtime.compiled:
            raise ValueError('R5 has no qualified compiled path')
        self.config, self.seed, self.runtime = config, seed, runtime
        self.variant, self.spec = SINGLE, spec('B')
        self.reference_attention = False
        self._compiled_hidden = self._compiled_inference = None
        self._compiled_shapes = set()
        with torch.random.fork_rng(devices=[]):
            self.embedding = nn.Embedding(config.vocab, config.width)
            self.layers = nn.ModuleList(MatchedSingleLayer(config, i) for i in range(config.layers))
            self.final_norm = RMSNorm(config.width, config.norm_eps)
        self._initialize_matched()
        if runtime.precision == 'fp64': self.double()

    @torch.no_grad()
    def _initialize_matched(self) -> None:
        if self.embedding.weight.is_meta: return
        self.embedding.weight.copy_(self._random(self.embedding.weight.shape, 'embedding'))
        self.final_norm.weight.fill_(1)
        for i, layer in enumerate(self.layers):
            prefix = f'layers.{i}'
            layer.qkv.weight.copy_(self._random(layer.qkv.weight.shape, prefix+'.qkv'))
            layer.output.weight.copy_(self._random(layer.output.weight.shape, prefix+'.output', True))
            layer.attention_norm.weight.fill_(1)
            layer.ffn_norm.weight.fill_(1)
            ffn = layer.ffns['0']
            ffn.up.weight.copy_(self._random(ffn.up.weight.shape, prefix+'.matched_ffn.up'))
            ffn.down.weight.copy_(self._random(ffn.down.weight.shape, prefix+'.matched_ffn.down', True)
                                  * math.sqrt(4*self.config.width/ffn.up.out_features))

    def method_identity(self) -> dict:
        return {
            'version': VERSION, 'family': SINGLE, 'mode': 'ffn_5p5d', 'streams': 1,
            'qkv_read': 'same_normalized_single_stream', 'attention_output_projections': 1,
            'controllers': [], 'lora': False, 'residual': 'identity_plus_own_update',
            'ffn': {'input': self.config.width, 'hidden': 11*self.config.width//2,
                    'output': self.config.width, 'all_layers_including_last': True,
                    'activation': 'gelu_tanh', 'bias': False,
                    'normalization': 'single_stream_rms_D_gain',
                    'read_init_std': self.config.init_std,
                    'write_init_std': self.config.init_std/math.sqrt(2*self.config.layers)*math.sqrt(8/11),
                    'initialization_namespace': 'qstreams-v2.0/seed/layers.i.matched_ffn.up_or_down',
                    'no_zero_padded_expansion': True},
            'final_read': 'single_stream_then_final_norm', 'production_training_ready': False,
            'gradient_contract': gradient_contract(self.config, SINGLE, 'ffn_5p5d'),
        }


def build_model(config: ModelConfig, family: str, mode: str, seed: int = 19,
                runtime: RuntimeConfig | None = None) -> Decoder:
    validate_choice(family, mode)
    if family == SINGLE:
        return MatchedSingleDecoder(config, seed, runtime)
    return IndependentFFNDecoder(config, seed, runtime,
                                 readout='main' if mode.endswith('_main') else 'sum')
