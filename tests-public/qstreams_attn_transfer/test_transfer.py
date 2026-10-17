import io
import pytest
import torch

from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_v2_32.model import Decoder
from qstreams_attn_transfer import TransferDecoder, FAMILIES, MODES, SEEDS, parameter_count, run_order
from qstreams_attn_transfer.config import FIXED_READ_MODES, MULTI_OUTPUT_MODES, LORA_OUTPUT_MODES, LORA_FFN_MODES, TARGETS, STEPS, WARMUP
from qstreams_attn_transfer.controllers import residual_write_only


def make(family, mode='base', precision='fp64'):
    return TransferDecoder(ModelConfig.tiny(), family, mode, 19,
                           RuntimeConfig(precision=precision), lora_rank=4)


@pytest.mark.parametrize('family', FAMILIES)
def test_base_preserves_original_function_and_all_parameters(family):
    old = Decoder(ModelConfig.tiny(), family, 19, RuntimeConfig(precision='fp64'))
    new = make(family)
    assert old.state_dict().keys() == new.state_dict().keys()
    for name, value in old.state_dict().items():
        assert torch.equal(value, new.state_dict()[name])
    ids = torch.randint(0, 41, (2, 6))
    assert torch.equal(old(ids, return_logits=True).logits, new(ids, return_logits=True).logits)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('precision', ('fp64', 'fp32'))
def test_pruned_controller_retains_residual_write_values_and_gradients(family, precision):
    original = make(family, precision=precision).layers[0].controllers[0]
    with torch.no_grad():
        for p in original.parameters():
            p.add_(torch.randn_like(p) * .08)
    pruned = residual_write_only(original)
    dtype = torch.float64 if precision == 'fp64' else torch.float32
    x = torch.randn(2, 5, 4, 16, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    _, res0, write0, _ = original(x)
    _, res1, write1, _ = pruned(y)
    tol = dict(atol=1e-9, rtol=1e-7) if precision == 'fp64' else dict(atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(res0, res1, **tol)
    torch.testing.assert_close(write0, write1, **tol)
    wr, ww = torch.randn_like(res0), torch.randn_like(write0)
    ((res0 * wr).sum() + (write0 * ww).sum()).backward()
    ((res1 * wr).sum() + (write1 * ww).sum()).backward()
    torch.testing.assert_close(x.grad, y.grad, **tol)
    old = dict(original.named_parameters())
    for name, p in pruned.named_parameters():
        expected = old[name].grad
        if family == 'HC' and name in ('static_alpha', 'alpha_projection'):
            expected = expected[:, 1:]
        elif family == 'MHC':
            if name == 'dynamic_projection': expected = expected[:, 4:]
            elif name == 'bias': expected = expected[4:]
            elif name == 'scales': expected = expected[1:]
        torch.testing.assert_close(p.grad, expected, **tol)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', MODES)
def test_real_shape_parameter_count_without_loading_weights(family, mode):
    config = ModelConfig(layers=16)
    with torch.device('meta'):
        model = TransferDecoder(config, family, mode)
    assert sum(p.numel() for p in model.parameters()) == parameter_count(config, family, mode)
    if mode in FIXED_READ_MODES:
        assert parameter_count(config, family, 'qkv') < parameter_count(config, family, 'base')
        assert parameter_count(config, family, 'merged') == parameter_count(config, family, 'qkv')
    if mode in MULTI_OUTPUT_MODES:
        assert len(model.layers[-1].side_outputs) == 3
        reference = 'base' if mode == 'o' else 'qkv'
        assert parameter_count(config, family, mode) - parameter_count(config, family, reference) == 3_145_728
    if mode in LORA_OUTPUT_MODES:
        assert len(model.layers[-1].output_lora) == 3
        assert len(model.layers[-1].side_outputs) == 0
        reference = 'qkv' if mode in FIXED_READ_MODES else 'base'
        expected = 393_216 + (983_040 if mode in LORA_FFN_MODES else 0)
        assert parameter_count(config, family, mode) - parameter_count(config, family, reference) == expected
    if mode in LORA_FFN_MODES:
        assert len(model.layers[-1].ffn_lora) == 3
        reference = 'qkv' if mode in FIXED_READ_MODES else 'base'
        expected = 983_040 + (393_216 if mode in LORA_OUTPUT_MODES else 0)
        assert parameter_count(config, family, mode) - parameter_count(config, family, reference) == expected
        for branch in model.layers[-1].ffn_lora:
            assert branch.down_projection.shape == (16, 1024)
            assert branch.up_projection.shape == (256, 16)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('read_mode,full_mode', (('base', 'o'), ('qkv', 'qkv_o')))
def test_output_projection_copies_start_equivalent_but_are_independent(family, read_mode, full_mode):
    read = make(family, read_mode)
    full = make(family, full_mode)
    # Also compare away from the controllers' special initialization.
    with torch.no_grad():
        for source, target in zip(read.layers, full.layers):
            for p in source.controllers.parameters():
                p.add_(torch.randn_like(p) * .03)
            target.controllers.load_state_dict(source.controllers.state_dict())
    ids = torch.randint(0, 41, (2, 6))
    torch.testing.assert_close(read(ids).hidden, full(ids).hidden, atol=1e-12, rtol=1e-12)
    for layer in full.layers:
        weights = [layer.output.weight, *(x.weight for x in layer.side_outputs)]
        assert len({x.data_ptr() for x in weights}) == 4
        assert all(torch.equal(x, weights[0]) for x in weights)
    last = full.layers[-1]
    before = full(ids).hidden.detach()
    with torch.no_grad(): last.side_outputs[2].weight.add_(torch.randn_like(last.output.weight) * .2)
    assert not torch.allclose(before, full(ids).hidden)


@pytest.mark.parametrize('family', FAMILIES)
def test_merged_read_matches_independent_normalize_then_mean_reference_and_gradients(family):
    model = make(family, 'merged')
    layer = model.layers[0]
    gain = layer.controllers[0].norm_gain if family == 'GR' else layer.attention_norm.weight
    with torch.no_grad():
        gain.uniform_(.3, 1.7)
    h = (torch.randn(2, 6, 4, 16, dtype=torch.float64)
         * torch.tensor([.2, .7, 3., 9.], dtype=torch.float64)[None, None, :, None]).requires_grad_()
    reads, _, _, _ = layer.controllers[0](h)
    detail = model._merged_attention(layer, reads, torch.arange(6), None, 0)[2]
    normalized = h / torch.sqrt(h.square().mean(-1, keepdim=True) + model.config.norm_eps)
    shared = (normalized * gain)[..., 1:, :].mean(-2)
    expected = [(shared @ layer.qkv.weight[i*16:(i+1)*16].T).reshape(2, 6, 2, 8).transpose(1, 2)
                for i in range(3)]
    probes = [torch.randn_like(x) for x in expected]
    actual = [detail[k] for k in ('q', 'k', 'v')]
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-10)
    variables = (h, layer.qkv.weight, gain)
    actual_grad = torch.autograd.grad(sum((x*p).sum() for x, p in zip(actual, probes)), variables)
    expected_grad = torch.autograd.grad(sum((x*p).sum() for x, p in zip(expected, probes)), variables)
    for x, y in zip(actual_grad, expected_grad):
        torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-9)
    assert torch.count_nonzero(actual_grad[0][..., 0, :]) == 0
    if family != 'GR':
        merged_raw = h[..., 1:, :].mean(-2)
        norm_after_merge = merged_raw / torch.sqrt(merged_raw.square().mean(-1, keepdim=True)
                                                  + model.config.norm_eps) * gain
        assert not torch.allclose(shared, norm_after_merge)


@pytest.mark.parametrize('family', FAMILIES)
def test_merged_and_role_attention_agree_when_selected_streams_are_identical(family):
    merged, split = make(family, 'merged'), make(family, 'qkv')
    h = torch.randn(2, 6, 1, 16, dtype=torch.float64).expand(-1, -1, 4, -1)
    left_reads = merged.layers[0].controllers[0](h)[0]
    right_reads = split.layers[0].controllers[0](h)[0]
    left, left_kv, _ = merged._merged_attention(merged.layers[0], left_reads, torch.arange(6), None, 0)
    right, right_kv, _ = split._attention(split.layers[0], right_reads, torch.arange(6), None, 0, True)
    for x, y in ((left, right), (left_kv.key, right_kv.key), (left_kv.value, right_kv.value)):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize('family', FAMILIES)
def test_qkv_consumes_separate_slots_before_residual_mixing(family):
    model = make(family, 'qkv')
    layer = model.layers[0]
    h = torch.randn(2, 6, 4, 16, dtype=torch.float64)
    def detail(state):
        reads, _, _, _ = layer.controllers[0](state)
        return model._attention(layer, reads, torch.arange(6), None, 0, True)[2]
    before = detail(h)
    for slot, key in ((1, 'q'), (2, 'k'), (3, 'v')):
        changed = h.clone()
        changed[..., slot, :] += torch.randn_like(changed[..., slot, :])
        after = detail(changed)
        assert not torch.equal(before[key], after[key])
        for other in {'q', 'k', 'v'} - {key}:
            assert torch.equal(before[other], after[other])
    changed = h.clone(); changed[..., 0, :] += 10
    assert all(torch.equal(before[k], detail(changed)[k]) for k in ('q', 'k', 'v'))


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', MODES[1:])
def test_finite_gradients_causality_and_incremental_cache_after_update(family, mode):
    model = make(family, mode)
    ids = torch.randint(0, 41, (2, 6))
    targets = torch.randint(0, 41, ids.shape)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.loss(ids, targets).loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step(); model.eval()
    with torch.no_grad():
        full = model(ids, return_logits=True).logits
        changed = ids.clone(); changed[:, 4:] = (changed[:, 4:] + 1) % 41
        torch.testing.assert_close(full[:, :4], model(changed, return_logits=True).logits[:, :4], atol=1e-9, rtol=1e-7)
        cache, pieces = None, []
        for start, end in ((0, 2), (2, 3), (3, 6)):
            result = model(ids[:, start:end], cache=cache, use_cache=True, return_logits=True)
            cache = result.cache; pieces.append(result.logits)
        torch.testing.assert_close(full, torch.cat(pieces, 1), atol=1e-9, rtol=1e-7)
        assert cache.length == 6
        buffer = io.BytesIO(); torch.save(model.state_dict(), buffer); buffer.seek(0)
        restored = make(family, mode)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        assert torch.equal(full, restored(ids, return_logits=True).logits)


def test_exact_matrix_and_training_extent():
    rows = run_order()
    assert len(rows) == 99 and len({tuple(r.values()) for r in rows}) == 99
    for seed in SEEDS:
        assert {(r['family'], r['mode']) for r in rows if r['seed'] == seed} == {(f, m) for f in FAMILIES for m in MODES}
    order = [[r['condition'] for r in rows if r['seed'] == seed] for seed in SEEDS]
    assert order[1] == order[0][::-1]
    assert order[2] == order[0][16:] + order[0][:16]
    assert TARGETS == STEPS * 32 * 1024 == 299_991_040
    assert WARMUP == 458


def test_compiled_path_cannot_silently_use_unmodified_parent_forward():
    with pytest.raises(ValueError, match='no qualified compiled'):
        TransferDecoder(ModelConfig.tiny(), 'HC', 'qkv', runtime=RuntimeConfig(compiled=True))
