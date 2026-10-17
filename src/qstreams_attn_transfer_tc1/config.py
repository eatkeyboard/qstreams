"""TC1 changes two implementations, not the 141-run design or its order."""
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-tc1-terminal-pruning-cpu-v1'
R5_PROTOCOL_SHA256 = 'abfbbdcfe65d338d6c2a7a82a2cd4a7229ae7b1fc6fa4423ede9cd2131638b38'
AFFECTED_CONDITIONS = (('JOINT_FFN', 'qkv_o_bottleneck_main'),
                       ('INDEPENDENT_FFN', 'qkv_o_independent_main'))


def validate_choice(family, mode):
    if (family, mode) not in AFFECTED_CONDITIONS:
        raise ValueError(f'Condition is outside TC1: {family}/{mode}')


def removed_slices(config: ModelConfig, family: str, mode: str) -> list[dict]:
    validate_choice(family, mode)
    config.validate()
    d, prefix = config.width, f'layers.{config.layers-1}'
    rows = [{'parameter': prefix+'.joint_ffn.write.weight', 'axis': 0,
             'start': d, 'stop': 4*d, 'parameters': 3*d*d}]
    if family == 'INDEPENDENT_FFN':
        rows += [{'parameter': prefix+'.joint_ffn.read.weight', 'axis': 1,
                  'start': d, 'stop': 4*d, 'parameters': 3*d*d}]
        rows += [{'parameter': prefix+f'.side_outputs.{j}.weight', 'axis': None,
                  'start': None, 'stop': None, 'parameters': d*d} for j in range(3)]
    return rows


def parameter_count(config: ModelConfig, family: str, mode: str) -> int:
    removed = sum(row['parameters'] for row in removed_slices(config, family, mode))
    d = config.width
    return config.vocab*d+config.layers*(15*d*d+2*d)+d-removed


def gradient_contract(config: ModelConfig, family: str, mode: str) -> dict:
    return {
        'removed_from_old_identity': removed_slices(config, family, mode),
        'expected_zero_task_gradient_slices': [],
        'expected_zero_task_gradient_parameters': 0,
        'all_retained_attention_and_ffn_blocks_require_task_gradient': True,
        'last_qkv_projections_remain_live': True,
        'optimizer_decay_is_not_task_gradient_or_opening': True,
        'stored_parameters': parameter_count(config, family, mode),
    }
