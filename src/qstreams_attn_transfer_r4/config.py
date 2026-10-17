"""Append three readout-ablation runs without changing the preceding 129."""
from qstreams_attn_transfer.config import SEEDS
from qstreams_attn_transfer_r3.config import (
    CONDITION as REFERENCE_CONDITION, FAMILY, combined_order as previous_order,
    parameter_count,
)
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r4-main-readout-cpu-v1'
MODE = 'qkv_o_bottleneck_main'
CONDITION = f'{FAMILY}_{MODE}'
R3_PROTOCOL_SHA256 = '3b0c2f4f72a2fb83c15e30ced1d03265a7c7155979fa2b8da2104c3fe5cf5528'


def additional_order() -> list[dict]:
    return [{'seed': seed, 'family': FAMILY, 'mode': MODE, 'condition': CONDITION}
            for seed in SEEDS]


def combined_order() -> list[dict]:
    return previous_order() + additional_order()


def planned_comparisons() -> list[dict]:
    return [{'treatment': CONDITION, 'reference': REFERENCE_CONDITION}]


def readout_gradient_contract(config: ModelConfig) -> dict:
    config.validate()
    return {
        'expected_zero_task_gradient': {
            'parameter': f'layers.{config.layers-1}.joint_ffn.write.weight',
            'axis': 0, 'start': config.width, 'stop': 4*config.width,
            'stream_slots': [1, 2, 3], 'parameters': 3*config.width**2,
        },
        'retain_and_compute_all_four_ffn_output_blocks': True,
        'last_attention_side_projections_require_nonzero_task_gradient': True,
        'earlier_ffn_side_output_blocks_require_nonzero_task_gradient': True,
        'optimizer_decay_is_not_task_gradient_or_branch_opening': True,
        'stored_parameters_equal_sum_readout': parameter_count(config),
    }
