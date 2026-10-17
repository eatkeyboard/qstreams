import json
from itertools import product
from pathlib import Path

import pytest
import torch

from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_attn_transfer import FAMILIES, MODES, TransferDecoder, parameter_count, run_order
from qstreams_attn_transfer.config import FIXED_READ_MODES, LORA_OUTPUT_MODES, LORA_FFN_MODES
from qstreams_attn_transfer.factorial import CELLS, EXTRA_CONTROLS, FACTORS, factorial_contrasts


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('base_mode,mode', (('base', 'ffn_lora'), ('qkv', 'qkv_ffn_only_lora')))
def test_ffn_only_preserves_attention_path_while_ffn_factors_are_open(family, base_mode, mode):
    cfg, runtime = ModelConfig.tiny(), RuntimeConfig(precision='fp64')
    base = TransferDecoder(cfg, family, base_mode, 19, runtime, lora_rank=4)
    model = TransferDecoder(cfg, family, mode, 19, runtime, lora_rank=4)
    identity = model.transfer_identity()
    assert identity['output_parameterization'] == 'shared'
    assert identity['effective_output_maps'] == identity['output_projections'] == 1
    assert identity['low_rank_branch_count'] == 0
    assert identity['lora_rank'] is identity['lora_alpha'] is None
    assert identity['ffn_lora_rank'] == identity['ffn_lora_alpha'] == 4
    assert not any('.output_lora.' in name or '.side_outputs.' in name
                   for name, _ in model.named_parameters())
    with torch.no_grad():
        for layer in model.layers:
            for branch in layer.ffn_lora:
                branch.up_projection.normal_(std=.2)
    h = torch.randn(2, 6, 4, 16, dtype=torch.float64)
    for left, right in zip(base.layers, model.layers):
        a = base._generic_layer(left, h, torch.arange(6), None, 0, True)[2]
        b = model._generic_layer(right, h, torch.arange(6), None, 0, True)[2]
        for key in ('q', 'k', 'v', 'attention_updates', 'streams_after_attention'):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        assert not torch.allclose(a['streams_after'], b['streams_after'])


@pytest.mark.parametrize('mode', ('ffn_lora', 'qkv_ffn_only_lora'))
@pytest.mark.parametrize('rank', (0, -1, 17, 1.5, True))
def test_ffn_only_rejects_invalid_rank_in_model_and_count(mode, rank):
    cfg = ModelConfig.tiny()
    with pytest.raises(ValueError, match='LoRA rank'):
        TransferDecoder(cfg, 'HC', mode, lora_rank=rank)
    with pytest.raises(ValueError, match='LoRA rank'):
        parameter_count(cfg, 'HC', mode, lora_rank=rank)


def test_complete_factorial_and_machine_protocol_match_actual_switches():
    protocol = json.loads((Path(__file__).resolve().parents[2]
                           / 'protocol/qstreams-attn-transfer-r1.json').read_text(encoding='utf-8'))
    assert set(CELLS) == set(product((0, 1), repeat=3))
    assert len(set(CELLS.values())) == 8
    assert set(MODES) == set(CELLS.values()) | set(EXTRA_CONTROLS)
    assert not set(CELLS.values()) & set(EXTRA_CONTROLS)
    for (q, a, f), mode in CELLS.items():
        assert (mode in FIXED_READ_MODES, mode in LORA_OUTPUT_MODES, mode in LORA_FFN_MODES) == (q, a, f)
    assert protocol['run_order'] == run_order()
    assert protocol['scope']['total_runs'] == len(run_order()) == 99
    assert protocol['scope']['total_targets'] == 99 * 299_991_040
    assert protocol['factorial']['contrasts'] == factorial_contrasts()
    assert protocol['factorial']['cells'] == [dict(zip(FACTORS, bits), mode=mode)
                                              for bits, mode in CELLS.items()]
    assert protocol['factorial']['factorial_runs'] == 72
    assert protocol['factorial']['extra_control_runs'] == 27
    for row in protocol['parameters']:
        for mode in MODES:
            assert row[mode] == parameter_count(ModelConfig(layers=16), row['family'], mode)


def test_contrasts_recover_known_main_pair_and_triple_effects_without_control_leakage():
    # Independent centered expansion: each switch difference is one, so averaged
    # finite differences recover exactly the coefficient of the affected factors.
    q, a, f = FACTORS
    coeff = {(q,): 2., (a,): 3., (f,): 5., (q, a): 7.,
             (q, f): 11., (a, f): 13., (q, a, f): 17.}
    values = {}
    for bits, mode in CELLS.items():
        x = dict(zip(FACTORS, (b - .5 for b in bits)))
        value = 100.
        for factors, c in coeff.items():
            term = c
            for factor in factors:
                term *= x[factor]
            value += term
        values[mode] = value
    contrasts = factorial_contrasts()
    assert len(contrasts) == 25
    for name, weights in contrasts.items():
        assert sum(weights.values()) == 0
        assert not set(weights) & set(EXTRA_CONTROLS)
        actual = sum(values[mode] * w for mode, w in weights.items())
        varying_text, _, fixed_text = name.partition('|')
        varying = tuple(varying_text.split('*'))
        fixed = dict(item.split('=') for item in fixed_text.split(',') if item)
        expected = 0.
        for factors, c in coeff.items():
            if not set(varying) <= set(factors):
                continue
            term = c
            for factor in set(factors) - set(varying):
                term *= int(fixed[factor]) - .5 if factor in fixed else 0.
            expected += term
        assert actual == expected, name
