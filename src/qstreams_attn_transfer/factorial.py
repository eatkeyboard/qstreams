"""Predeclared CE contrasts for the eight cells, paired within family and seed."""

from itertools import combinations, product


FACTORS = ('mqkv_read', 'attention_output_lora', 'ffn_down_lora')
CELLS = {
    (0, 0, 0): 'base',
    (0, 0, 1): 'ffn_lora',
    (0, 1, 0): 'o_lora',
    (0, 1, 1): 'o_ffn_lora',
    (1, 0, 0): 'qkv',
    (1, 0, 1): 'qkv_ffn_only_lora',
    (1, 1, 0): 'qkv_lora',
    (1, 1, 1): 'qkv_ffn_lora',
}
EXTRA_CONTROLS = ('merged', 'o', 'qkv_o')


def factorial_contrasts() -> dict[str, dict[str, float]]:
    """Return on-minus-off differences, averaged only over unspecified factors.

    Seven marginal effects/interactions plus 12 conditional simple effects and
    six conditional pair interactions. A three-way interaction is the change
    in a pair interaction between the third factor's two levels. No seed or
    family pooling is performed here.
    """
    contrasts = {}
    for degree in (1, 2, 3):
        for varying in combinations(range(3), degree):
            other = tuple(i for i in range(3) if i not in varying)
            label = '*'.join(FACTORS[i] for i in varying)

            def weights(fixed: dict[int, int]) -> dict[str, float]:
                divisor = 2 ** (len(other) - len(fixed))
                return {
                    mode: (-1.0) ** sum(1 - bits[i] for i in varying) / divisor
                    for bits, mode in CELLS.items()
                    if all(bits[i] == level for i, level in fixed.items())
                }

            contrasts[label] = weights({})
            if other:
                for levels in product((0, 1), repeat=len(other)):
                    fixed = dict(zip(other, levels))
                    suffix = ','.join(f'{FACTORS[i]}={fixed[i]}' for i in other)
                    contrasts[f'{label}|{suffix}'] = weights(fixed)
    return contrasts
