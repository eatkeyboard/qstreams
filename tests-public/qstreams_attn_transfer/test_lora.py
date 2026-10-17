import pytest
import torch
from torch.nn import functional as F

from qstreams_v2_32.config import ModelConfig, RuntimeConfig, decay_parameter
from qstreams_attn_transfer import TransferDecoder, FAMILIES
from qstreams_attn_transfer.lora import LowRankOutputDelta

PAIRS = (('base', 'o_lora'), ('qkv', 'qkv_lora'))


def make(family, mode, seed=19, rank=4):
    return TransferDecoder(ModelConfig.tiny(), family, mode, seed,
                           RuntimeConfig(precision='fp64'), lora_rank=rank)


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_low_rank_delta_matches_dense_matrix_value_and_derivatives(dtype):
    delta = LowRankOutputDelta(8, 3, seed=19, dtype=dtype)
    with torch.no_grad():
        delta.up_projection.normal_(std=.07)
    x = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    A = delta.down_projection.detach().clone().requires_grad_()
    B = delta.up_projection.detach().clone().requires_grad_()
    actual = delta(x)
    expected = y @ (B @ A).T
    tol = dict(atol=1e-12, rtol=1e-10) if dtype == torch.float64 else dict(atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, expected, **tol)
    probe = torch.randn_like(actual)
    left = torch.autograd.grad((actual * probe).sum(), (x, delta.down_projection, delta.up_projection))
    right = torch.autograd.grad((expected * probe).sum(), (y, A, B))
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, **tol)
    assert torch.linalg.matrix_rank(B @ A) <= 3


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('base_mode,lora_mode', PAIRS)
def test_zero_delta_preserves_initial_function_parameters_and_global_rng(family, base_mode, lora_mode):
    before = torch.get_rng_state()
    base = make(family, base_mode)
    after_base = torch.get_rng_state()
    torch.set_rng_state(before)
    lora = make(family, lora_mode)
    assert torch.equal(after_base, torch.get_rng_state())
    for name, value in base.state_dict().items():
        assert torch.equal(value, lora.state_dict()[name])
    ids = torch.randint(0, 41, (2, 6))
    assert torch.equal(base(ids, return_logits=True).logits, lora(ids, return_logits=True).logits)
    for layer in lora.layers:
        assert layer.output.weight.requires_grad
        factors = [p for delta in layer.output_lora for p in delta.parameters()]
        assert len({p.data_ptr() for p in factors}) == 6
        assert all(torch.count_nonzero(d.up_projection) == 0 for d in layer.output_lora)
        assert not torch.equal(layer.output_lora[0].down_projection, layer.output_lora[1].down_projection)
    identity = lora.transfer_identity()
    assert identity['lora_rank'] == identity['lora_alpha'] == 4
    assert identity['output_projections'] == 1 and identity['effective_output_maps'] == 4
    assert identity['low_rank_branch_count'] == 3
    assert identity['shared_output_trainable'] is True


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('base_mode,lora_mode', PAIRS)
def test_shared_output_and_three_deltas_match_dense_per_stream_write_and_gradients(family, base_mode, lora_mode):
    model = make(family, lora_mode)
    layer = model.layers[-1]
    with torch.no_grad():
        for delta in layer.output_lora:
            delta.up_projection.normal_(std=.07)
    h = torch.randn(2, 6, 4, 16, dtype=torch.float64)
    positions = torch.arange(6)
    _, _, trace = model._generic_layer(layer, h, positions, None, 0, True)
    reads, _, write, _ = layer.controllers[0](h)
    a, _, _ = model._attention(layer, reads, positions, None, 0, base_mode == 'qkv')
    # CPU mathematical reference only; no assumption of BF16 fused equivalence.
    W = layer.output.weight.detach().clone().requires_grad_()
    factors = [(d.down_projection.detach().clone().requires_grad_(),
                d.up_projection.detach().clone().requires_grad_()) for d in layer.output_lora]
    matrices = [W, *(W + B @ A for A, B in factors)]
    expected = torch.stack([F.linear(a.detach(), w) for w in matrices], -2) * write.detach()[..., None]
    torch.testing.assert_close(trace['attention_updates'], expected, atol=1e-11, rtol=1e-9)
    probe = torch.randn_like(expected)
    actual_vars = [layer.output.weight, *(p for d in layer.output_lora for p in (d.down_projection, d.up_projection))]
    expected_vars = [W, *(p for pair in factors for p in pair)]
    actual_grads = torch.autograd.grad((trace['attention_updates'] * probe).sum(), actual_vars)
    expected_grads = torch.autograd.grad((expected * probe).sum(), expected_vars)
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('base_mode,lora_mode', PAIRS)
def test_all_factors_receive_gradients_by_second_update_and_base_is_trainable(family, base_mode, lora_mode):
    model = make(family, lora_mode)
    ids, targets = torch.randint(0, 41, (2, 6)), torch.randint(0, 41, (2, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.1)
    initial = model.layers[0].output.weight.detach().clone()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        model.loss(ids, targets).loss.backward()
        for layer in model.layers:
            assert torch.count_nonzero(layer.output.weight.grad) > 0
            for delta in layer.output_lora:
                assert torch.count_nonzero(delta.up_projection.grad) > 0
                if step == 0:
                    assert torch.count_nonzero(delta.down_projection.grad) == 0
                else:
                    assert torch.count_nonzero(delta.down_projection.grad) > 0
        optimizer.step()
    assert not torch.equal(initial, model.layers[0].output.weight)
    for name, p in model.named_parameters():
        if '.output_lora.' in name:
            assert decay_parameter(name) and p.requires_grad


def test_factor_initialization_is_paired_across_read_modes_and_seed_specific():
    host, role = make('HC', 'o_lora'), make('HC', 'qkv_lora')
    other_seed = make('HC', 'o_lora', seed=23)
    for a, b, c in zip(host.layers, role.layers, other_seed.layers):
        for x, y, z in zip(a.output_lora, b.output_lora, c.output_lora):
            assert torch.equal(x.down_projection, y.down_projection)
            assert not torch.equal(x.down_projection, z.down_projection)


@pytest.mark.parametrize('rank', (0, -1, 9, 1.5, True))
def test_invalid_rank_is_rejected(rank):
    with pytest.raises(ValueError, match='LoRA rank'):
        LowRankOutputDelta(8, rank, seed=19)
