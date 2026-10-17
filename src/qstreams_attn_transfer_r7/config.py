"""Append exactly eighteen exploratory runs; never mutate the prior144."""
from __future__ import annotations

from qstreams_attn_transfer.config import FAMILIES, SEEDS, TARGETS
from qstreams_attn_transfer_r2.config import parameter_count as parent_count
from qstreams_attn_transfer_r6.config import combined_order as prior_order
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r7-host-main-cpu-v1'
FULL_PARENT = 'qkv_o_full_ffn_lora'
PARENTS = {'base_main': 'base', FULL_PARENT+'_main': FULL_PARENT}
NEW_CONDITIONS = tuple((f, m) for f in FAMILIES for m in PARENTS)


def validate_choice(family: str, mode: str) -> None:
    if (family, mode) not in NEW_CONDITIONS:
        raise ValueError(f'Undefined R7 condition: {family}/{mode}')


def removed_parameters(config: ModelConfig, family: str, mode: str, rank: int = 16) -> int:
    validate_choice(family, mode)
    config.validate()
    if type(rank) is not int or not 1 <= rank <= config.width:
        raise ValueError('Invalid LoRA rank')
    d = config.width
    controller = {'HC': 3*d+15, 'MHC': 12*d+3, 'GR': 12*d}[family]
    return controller + (3*5*d*rank if PARENTS[mode] == FULL_PARENT else 0)


def parameter_count(config: ModelConfig, family: str, mode: str, rank: int = 16) -> int:
    validate_choice(family, mode)
    return parent_count(config, family, PARENTS[mode], rank=rank) - removed_parameters(
        config, family, mode, rank)


def additional_order() -> list[dict]:
    result = []
    for i, seed in enumerate(SEEDS):
        conditions = list(NEW_CONDITIONS)
        if i == 1:
            conditions.reverse()
        elif i == 2:
            conditions = conditions[3:]+conditions[:3]
        result.extend({'seed': seed, 'family': f, 'mode': m, 'condition': f'{f}_{m}'}
                      for f, m in conditions)
    return result


def combined_order() -> list[dict]:
    previous = prior_order()
    if len(previous) != 144:
        raise RuntimeError('Previous144 changed')
    return previous + additional_order()


def contrasts() -> dict[str, dict[str, int]]:
    rows = {}
    for f in FAMILIES:
        for main, parent in PARENTS.items():
            rows[f'{f}_{parent}_main_minus_sum'] = {f'{f}_{main}': 1, f'{f}_{parent}': -1}
        rows[f'{f}_readout_by_full_background'] = {
            f'{f}_{FULL_PARENT}_main': 1, f'{f}_{FULL_PARENT}': -1,
            f'{f}_base_main': -1, f'{f}_base': 1}
    return rows


def retained_slice(value, name: str, config: ModelConfig, family: str):
    """Map existing names to retained terminal slices for paired initialization/audits."""
    prefix = f'layers.{config.layers-1}.controllers.1.'
    if not name.startswith(prefix):
        return value
    key = name[len(prefix):]
    if family == 'HC':
        if key in ('static_alpha', 'alpha_projection'):
            return value[:, :2]
        if key == 'static_beta':
            return value[:1]
    elif family == 'MHC' and key in ('dynamic_projection', 'bias'):
        n = config.streams
        indices = list(range(n+1)) + list(range(2*n, 2*n+n*n))
        return value[..., indices]
    elif family == 'GR' and key == 'write.weight':
        return value[:1]
    return value
