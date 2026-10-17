"""The requested 16x256, 300M-target comparison, separate from frozen F1."""

from qstreams_v2_32.config import ModelConfig

VERSION = 'qstreams-attn-transfer-r1-99-factorial-lora16-cpu-draft'
FAMILIES = ('HC', 'MHC', 'GR')
MODES = ('base', 'merged', 'qkv', 'o', 'qkv_o', 'o_lora', 'qkv_lora',
         'o_ffn_lora', 'qkv_ffn_lora', 'ffn_lora', 'qkv_ffn_only_lora')
FIXED_READ_MODES = ('merged', 'qkv', 'qkv_o', 'qkv_lora', 'qkv_ffn_lora',
                    'qkv_ffn_only_lora')
MULTI_OUTPUT_MODES = ('o', 'qkv_o')
LORA_OUTPUT_MODES = ('o_lora', 'qkv_lora', 'o_ffn_lora', 'qkv_ffn_lora')
LORA_FFN_MODES = ('o_ffn_lora', 'qkv_ffn_lora', 'ffn_lora', 'qkv_ffn_only_lora')
LORA_MODES = tuple(m for m in MODES if m in LORA_OUTPUT_MODES or m in LORA_FFN_MODES)
LORA_RANK = 16
SEEDS = (1001, 2002, 3003)
NOMINAL_TARGETS = 300_000_000
STEPS = 9_155
TARGETS = 299_991_040
WARMUP = 458
QKV_SLOTS = (1, 2, 3)


def validate_choice(family: str, mode: str) -> None:
    if family not in FAMILIES or mode not in MODES:
        raise ValueError(f'Only HC/MHC/GR x {"/".join(MODES)} are defined')


def removed_read_parameters(config: ModelConfig, family: str) -> int:
    d, n = config.width, config.streams
    if family == 'HC':
        each = n + d  # Static pre column and its dynamic projection.
    elif family == 'MHC':
        each = n * d * n + n + 1  # Dynamic pre columns, bias, pre scale.
    elif family == 'GR':
        each = 2 * n * d * (d // 8)  # Read-only low-rank down/up matrices.
    else:
        raise ValueError(family)
    return config.layers * each


def parameter_count(config: ModelConfig, family: str, mode: str, *, lora_rank: int = LORA_RANK) -> int:
    validate_choice(family, mode)
    if mode in LORA_MODES and (type(lora_rank) is not int or not 1 <= lora_rank <= config.width):
        raise ValueError('LoRA rank must be an integer in [1, width]')
    total = config.parameters(family)
    if mode in FIXED_READ_MODES:
        total -= removed_read_parameters(config, family)
    if mode in MULTI_OUTPUT_MODES:
        # All four final-layer outputs remain live: the host sums all streams.
        total += config.layers * 3 * config.width ** 2
    if mode in LORA_OUTPUT_MODES:
        total += config.layers * 3 * 2 * config.width * lora_rank
    if mode in LORA_FFN_MODES:
        # Three deltas on the shared FFN's 4D->D projection, at every layer.
        total += config.layers * 3 * 5 * config.width * lora_rank
    return total


def run_order() -> list[dict[str, int | str]]:
    conditions = [(f, m) for f in FAMILIES for m in MODES]
    rows = []
    for i, seed in enumerate(SEEDS):
        order = conditions.copy()
        if i == 1:
            order.reverse()
        elif i == 2:
            half = len(order) // 2
            order = order[half:] + order[:half]
        rows.extend({'seed': seed, 'family': f, 'mode': m,
                     'condition': f'{f}_{m}'} for f, m in order)
    return rows
