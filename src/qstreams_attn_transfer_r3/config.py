"""One additional three-seed condition, appended to the existing 126-run scope."""
from qstreams_attn_transfer.config import SEEDS
from qstreams_attn_transfer_r2.config import combined_order as previous_order
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r3-joint-ffn-cpu-v1'
FAMILY = 'JOINT_FFN'
MODE = 'qkv_o_bottleneck'
CONDITION = f'{FAMILY}_{MODE}'
R2_PROTOCOL_SHA256 = '3794212c0ccad058b98724827242599da921ef4f0e9a8d14fae2d4c491e5f67b'


def additional_order():
    return [{'seed': seed, 'family': FAMILY, 'mode': MODE, 'condition': CONDITION}
            for seed in SEEDS]


def combined_order():
    return previous_order() + additional_order()


def parameter_count(config: ModelConfig):
    config.validate()
    d = config.width
    # Tied embedding; 3 QKV + 4 output + 8 FFN matrices, two shared RMS gains.
    return config.vocab*d + config.layers*(15*d*d + 2*d) + d


def planned_comparisons():
    """Whole-architecture comparisons, not a new level of the old FFN factor."""
    return [{'treatment': CONDITION, 'reference': f'{family}_{mode}'}
            for mode in ('qkv_o', 'qkv_o_full_ffn_lora')
            for family in ('HC', 'MHC', 'GR')]
