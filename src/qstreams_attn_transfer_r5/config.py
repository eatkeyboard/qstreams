"""Append nine authorized controls to the immutable 132-run prefix."""
from qstreams_attn_transfer.config import SEEDS
from qstreams_attn_transfer_r4.config import combined_order as previous_order
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r5-controls-cpu-v1'
R4_PROTOCOL_SHA256 = '99b4899564a7a1fb6643058ca4c61971bdc5cfaca3d0594a6f35a13edd726de3'
INDEPENDENT = 'INDEPENDENT_FFN'
SINGLE = 'SINGLE_MATCHED'
NEW_CONDITIONS = ((INDEPENDENT, 'qkv_o_independent'),
                  (INDEPENDENT, 'qkv_o_independent_main'),
                  (SINGLE, 'ffn_5p5d'))


def validate_choice(family: str, mode: str) -> None:
    if (family, mode) not in NEW_CONDITIONS:
        raise ValueError(f'Undefined R5 condition: {family}/{mode}')


def parameter_count(config: ModelConfig, family: str, mode: str) -> int:
    validate_choice(family, mode)
    config.validate()
    d = config.width
    return config.vocab*d + config.layers*(15*d*d+2*d) + d


def additional_order() -> list[dict]:
    rows = []
    for index, seed in enumerate(SEEDS):
        choices = list(NEW_CONDITIONS)
        if index == 1:
            choices.reverse()
        elif index == 2:
            choices = choices[1:] + choices[:1]
        rows.extend({'seed': seed, 'family': family, 'mode': mode,
                     'condition': f'{family}_{mode}'} for family, mode in choices)
    return rows


def combined_order() -> list[dict]:
    return previous_order() + additional_order()


def planned_contrasts() -> dict[str, dict[str, float]]:
    js, jm = 'JOINT_FFN_qkv_o_bottleneck', 'JOINT_FFN_qkv_o_bottleneck_main'
    ins, inm = f'{INDEPENDENT}_qkv_o_independent', f'{INDEPENDENT}_qkv_o_independent_main'
    single = f'{SINGLE}_ffn_5p5d'
    return {
        'joint_minus_independent_sum': {js: 1., ins: -1.},
        'joint_minus_independent_main': {jm: 1., inm: -1.},
        'joint_sum_minus_single': {js: 1., single: -1.},
        'joint_main_minus_single': {jm: 1., single: -1.},
        'independent_main_minus_sum': {inm: 1., ins: -1.},
        'ffn_by_readout_interaction': {jm: 1., js: -1., inm: -1., ins: 1.},
    }


def gradient_contract(config: ModelConfig, family: str, mode: str) -> dict:
    validate_choice(family, mode)
    config.validate()
    d, last = config.width, config.layers-1
    spans = []
    if family == INDEPENDENT and mode.endswith('_main'):
        for slot in (1, 2, 3):
            spans.append({'parameter': f'layers.{last}.side_outputs.{slot-1}.weight',
                          'axis': 0, 'start': 0, 'stop': d, 'stream_slot': slot})
            spans.append({'parameter': f'layers.{last}.joint_ffn.read.weight',
                          'axis': 1, 'start': slot*d, 'stop': (slot+1)*d, 'stream_slot': slot})
            spans.append({'parameter': f'layers.{last}.joint_ffn.write.weight',
                          'axis': 0, 'start': slot*d, 'stop': (slot+1)*d, 'stream_slot': slot})
    return {
        'expected_zero_task_gradient_slices': spans,
        'expected_zero_task_gradient_parameters': len(spans)*d*d,
        'all_other_parameter_blocks_require_task_gradient': True,
        'last_qkv_projections_remain_live': True,
        'retain_and_compute_all_branches': True,
        'optimizer_decay_is_not_task_gradient_or_opening': True,
        'stored_parameters': parameter_count(config, family, mode),
    }
