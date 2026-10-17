"""Standard B, reused without changing its forward graph or initial weights."""
import math

import torch

from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_v2_32.model import Decoder
from .config import FAMILY, MODE, VERSION, gradient_contract, validate_choice


class StandardSingleDecoder(Decoder):
    def __init__(self, config: ModelConfig, seed: int = 19,
                 runtime: RuntimeConfig | None = None):
        runtime = runtime or RuntimeConfig()
        runtime.validate()
        if runtime.compiled:
            raise ValueError('R6 has no qualified compiled path')
        # Core B uses private per-weight draws. Preserve the caller RNG also
        # across temporary nn.Module initialization, as in the other supplements.
        with torch.random.fork_rng(devices=[]):
            super().__init__(config, 'B', seed, runtime)

    def method_identity(self) -> dict:
        c = self.config
        return {
            'version': VERSION, 'family': FAMILY, 'mode': MODE, 'core_variant': 'B',
            'streams': 1, 'qkv_read': 'same_normalized_single_stream',
            'attention': 'standard_multi_head_causal_rope', 'qk_norm': False,
            'attention_output_projections': 1, 'controllers': [], 'lora': False,
            'residual': 'identity_plus_own_update',
            'ffn': {'input': c.width, 'hidden': 4*c.width, 'output': c.width,
                    'all_layers_including_last': True, 'activation': 'gelu_tanh',
                    'normalization': 'single_stream_rms_D_gain', 'bias': False,
                    'read_init_std': c.init_std,
                    'write_init_std': c.init_std/math.sqrt(2*c.layers),
                    'initialization_namespace': 'qstreams-v2.0/seed/layers.i.ffn.up_or_down',
                    'no_zero_padded_expansion': True},
            'final_read': 'single_stream_then_final_norm', 'head': 'tied_embedding',
            'dropout': False, 'production_training_ready': False,
            'gradient_contract': gradient_contract(c),
        }


def build_model(config: ModelConfig, family: str = FAMILY, mode: str = MODE,
                seed: int = 19, runtime: RuntimeConfig | None = None) -> StandardSingleDecoder:
    validate_choice(family, mode)
    return StandardSingleDecoder(config, seed, runtime)
