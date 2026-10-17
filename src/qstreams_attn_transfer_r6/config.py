"""Append only three standard-B runs to the approved TC1 141-run scope."""
from qstreams_attn_transfer.config import SEEDS
from qstreams_attn_transfer_r5.config import combined_order as previous_order
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r6-standard-baseline-cpu-v1'
TC1_PROTOCOL_SHA256 = 'a8b92ab7dfb5f86fc3b64f505b0ac8d40f23b4770c58e286fc82036dce908961'
FAMILY = 'SINGLE_STANDARD'
MODE = 'ffn_4d'
NEW_CONDITIONS = ((FAMILY, MODE),)
TARGETS_PER_RUN = 299_991_040


def validate_choice(family: str, mode: str) -> None:
    if (family, mode) not in NEW_CONDITIONS:
        raise ValueError(f'Undefined R6 condition: {family}/{mode}')


def parameter_count(config: ModelConfig, family: str = FAMILY, mode: str = MODE) -> int:
    validate_choice(family, mode)
    config.validate()
    d = config.width
    return config.vocab*d + config.layers*(12*d*d+2*d) + d


def additional_order() -> list[dict]:
    return [{'seed': seed, 'family': FAMILY, 'mode': MODE,
             'condition': f'{FAMILY}_{MODE}'} for seed in SEEDS]


def combined_order() -> list[dict]:
    return previous_order() + additional_order()


def reference_contrasts() -> dict[str, dict[str, float]]:
    """Exploratory paired context; earlier factorial/inference families stay intact."""
    reference = f'{FAMILY}_{MODE}'
    conditions = [f'{host}_base' for host in ('HC', 'MHC', 'GR')]
    conditions += ['MUDD_baseline', 'ATTNRES_FULL_baseline', 'DEPTH_ATTN_baseline',
                   'SINGLE_MATCHED_ffn_5p5d', 'JOINT_FFN_qkv_o_bottleneck',
                   'JOINT_FFN_qkv_o_bottleneck_main', 'INDEPENDENT_FFN_qkv_o_independent',
                   'INDEPENDENT_FFN_qkv_o_independent_main']
    return {condition+'_minus_standard_B': {condition: 1., reference: -1.}
            for condition in conditions}


def gradient_contract(config: ModelConfig) -> dict:
    return {'expected_zero_task_gradient_slices': [],
            'expected_zero_task_gradient_parameters': 0,
            'all_parameter_blocks_require_task_gradient': True,
            'per_layer_matrix_blocks': ['q', 'k', 'v', 'o', 'ffn_up', 'ffn_down'],
            'required_matrix_blocks': 6*config.layers,
            'include_last_layer_and_all_ffn_hidden_units': True,
            'optimizer_decay_is_not_task_gradient_or_opening': True,
            'stored_parameters': parameter_count(config)}
