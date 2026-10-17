"""Separate identities and order for the user-confirmed 126-run combined study."""
from __future__ import annotations

from itertools import product

from qstreams_attn_transfer.config import (
    FAMILIES, LORA_RANK, MODES, SEEDS, TARGETS, parameter_count as r1_parameter_count,
    run_order as r1_run_order,
)
from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r2-supplement27-cpu-v2-dc1'
R1_PROTOCOL_SHA256 = 'c1268749bd4b238e1e5893d59d984d996e148fb5d92edac59c38a87b812ab588'
NEW_MODES = ('o_full_ffn_lora', 'qkv_o_full_ffn_lora')
BASELINES = ('MUDD', 'ATTNRES_FULL', 'DEPTH_ATTN')
OUTPUT_LEVELS = ('shared', 'lora', 'full')
CELLS = {
    (0, 'shared', 0): 'base', (1, 'shared', 0): 'qkv',
    (0, 'shared', 1): 'ffn_lora', (1, 'shared', 1): 'qkv_ffn_only_lora',
    (0, 'lora', 0): 'o_lora', (1, 'lora', 0): 'qkv_lora',
    (0, 'lora', 1): 'o_ffn_lora', (1, 'lora', 1): 'qkv_ffn_lora',
    (0, 'full', 0): 'o', (1, 'full', 0): 'qkv_o',
    (0, 'full', 1): 'o_full_ffn_lora', (1, 'full', 1): 'qkv_o_full_ffn_lora',
}
EXTRA_CONTROL = 'merged'
NEW_CONDITIONS = tuple((f, m) for f in FAMILIES for m in NEW_MODES) + tuple(
    (f, 'baseline') for f in BASELINES)


def validate_choice(family: str, mode: str) -> None:
    if (family in FAMILIES and mode in (*MODES, *NEW_MODES)) or (
            family in BASELINES and mode == 'baseline'):
        return
    raise ValueError(f'Undefined R2 family/mode: {family}/{mode}')


def parameter_count(config: ModelConfig, family: str, mode: str, *, rank: int = LORA_RANK) -> int:
    validate_choice(family, mode)
    if type(rank) is not int or not 1 <= rank <= config.width:
        raise ValueError('Invalid LoRA rank')
    if family in FAMILIES:
        parent = {'o_full_ffn_lora': 'o', 'qkv_o_full_ffn_lora': 'qkv_o'}.get(mode, mode)
        extra = config.layers * 3 * 5 * config.width * rank if mode in NEW_MODES else 0
        return r1_parameter_count(config, family, parent, lora_rank=rank) + extra
    if family == 'MUDD':
        return config.parameters('MUDD')
    # Full AttnRes has a query and key-norm gain at each nontrivial read,
    # including the final read. The first singleton embedding read has neither.
    extra = 4 * config.layers * config.width if family == 'ATTNRES_FULL' else 0
    return config.parameters('B') + extra


def supplemental_order() -> list[dict[str, int | str]]:
    rows = []
    for index, seed in enumerate(SEEDS):
        conditions = list(NEW_CONDITIONS)
        if index == 1:
            conditions.reverse()
        elif index == 2:
            half = len(conditions) // 2
            conditions = conditions[half:] + conditions[:half]
        rows.extend({'seed': seed, 'family': family, 'mode': mode,
                     'condition': f'{family}_{mode}'} for family, mode in conditions)
    return rows


def combined_order() -> list[dict[str, int | str]]:
    """The first 99 identities and their order remain byte-for-byte representable."""
    return r1_run_order() + supplemental_order()


def marginal_contrasts() -> dict[str, dict[str, float]]:
    """Eleven independent categorical factorial contrasts, within host/seed.

    Q and F use on-minus-off. O has two independent contrasts: LoRA-shared
    and full-shared. Unspecified axes are averaged uniformly. Full-LoRA is
    a derived difference, never a numeric 0/1/2 slope.
    """
    q_axes = {'avg': {0: .5, 1: .5}, 'Q': {0: -1., 1: 1.}}
    o_axes = {'avg': dict.fromkeys(OUTPUT_LEVELS, 1 / 3),
              'O_lora_shared': {'shared': -1., 'lora': 1., 'full': 0.},
              'O_full_shared': {'shared': -1., 'lora': 0., 'full': 1.}}
    f_axes = {'avg': {0: .5, 1: .5}, 'F': {0: -1., 1: 1.}}
    result = {}
    for q, o, f in product(q_axes, o_axes, f_axes):
        if (q, o, f) == ('avg', 'avg', 'avg'):
            continue
        name = '*'.join(x for x in (q, o, f) if x != 'avg')
        result[name] = {mode: q_axes[q][bits[0]] * o_axes[o][bits[1]] * f_axes[f][bits[2]]
                        for bits, mode in CELLS.items()}
    return result


def simple_contrasts() -> dict[str, dict[str, float]]:
    """24 conditional comparisons: six Q, six F and twelve output pairs."""
    result = {}
    for output, ffn in product(OUTPUT_LEVELS, (0, 1)):
        result[f'Q|O={output},F={ffn}'] = {
            CELLS[(0, output, ffn)]: -1., CELLS[(1, output, ffn)]: 1.}
    for qkv, output in product((0, 1), OUTPUT_LEVELS):
        result[f'F|Q={qkv},O={output}'] = {
            CELLS[(qkv, output, 0)]: -1., CELLS[(qkv, output, 1)]: 1.}
    for qkv, ffn in product((0, 1), repeat=2):
        for off, on in (('shared', 'lora'), ('shared', 'full'), ('lora', 'full')):
            result[f'O_{on}_{off}|Q={qkv},F={ffn}'] = {
                CELLS[(qkv, off, ffn)]: -1., CELLS[(qkv, on, ffn)]: 1.}
    return result
