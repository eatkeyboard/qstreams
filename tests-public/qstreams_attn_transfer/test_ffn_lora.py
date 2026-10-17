import pytest
import torch
from torch.nn import functional as F

from qstreams_v2_32.config import ModelConfig, RuntimeConfig, decay_parameter
from qstreams_attn_transfer import FAMILIES, TransferDecoder

PAIRS = (('o_lora', 'o_ffn_lora'), ('qkv_lora', 'qkv_ffn_lora'),
         ('base', 'ffn_lora'), ('qkv', 'qkv_ffn_only_lora'))


def make(family, mode, seed=19, precision='fp64'):
    return TransferDecoder(ModelConfig.tiny(), family, mode, seed,
                           RuntimeConfig(precision=precision), lora_rank=4)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('base_mode,mode', PAIRS)
def test_zero_ffn_deltas_preserve_function_existing_parameters_and_rng(family, base_mode, mode):
    initial_rng = torch.get_rng_state()
    base = make(family, base_mode)
    base_rng = torch.get_rng_state()
    torch.set_rng_state(initial_rng)
    model = make(family, mode)
    assert torch.equal(base_rng, torch.get_rng_state())
    for name, value in base.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])
    ids = torch.randint(0, 41, (2, 6))
    assert torch.equal(base(ids, return_logits=True).logits, model(ids, return_logits=True).logits)
    for layer in model.layers:
        factors = [p for branch in layer.ffn_lora for p in branch.parameters()]
        assert len({p.data_ptr() for p in factors}) == 6
        assert all(torch.count_nonzero(b.up_projection) == 0 for b in layer.ffn_lora)
        assert all(decay_parameter(n) for n, _ in layer.named_parameters() if n.startswith('ffn_lora.'))
    identity = model.transfer_identity()
    assert identity['ffn_lora_target'] == 'down_only'
    assert identity['ffn_lora_rank'] == identity['ffn_lora_alpha'] == 4
    assert identity['ffn_low_rank_branch_count'] == 3
    assert identity['shared_ffn_trainable']


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', [p[1] for p in PAIRS])
@pytest.mark.parametrize('precision', ('fp32', 'fp64'))
def test_ffn_outputs_and_all_gradients_match_independent_dense_formula(family, mode, precision):
    model = make(family, mode, precision=precision)
    layer = model.layers[-1]
    ffn = layer.ffns['0']
    dtype = ffn.up.weight.dtype
    with torch.no_grad():
        for branch in layer.ffn_lora:
            branch.up_projection.normal_(std=.1)
    x = torch.randn(2, 6, 16, dtype=dtype, requires_grad=True)
    actual = model._ffn_stream_outputs(layer, x)
    y = x.detach().clone().requires_grad_()
    U = ffn.up.weight.detach().clone().requires_grad_()
    W = ffn.down.weight.detach().clone().requires_grad_()
    pairs = [(b.down_projection.detach().clone().requires_grad_(),
              b.up_projection.detach().clone().requires_grad_()) for b in layer.ffn_lora]
    hidden = F.gelu(F.linear(y, U), approximate='tanh')
    expected = torch.stack([F.linear(hidden, matrix)
                            for matrix in (W, *(W + B @ A for A, B in pairs))], -2)
    tol = dict(atol=1e-11, rtol=1e-9) if precision == 'fp64' else dict(atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(actual, expected, **tol)
    variables = [x, ffn.up.weight, ffn.down.weight,
                 *(p for b in layer.ffn_lora for p in (b.down_projection, b.up_projection))]
    references = [y, U, W, *(p for pair in pairs for p in pair)]
    probe = torch.randn_like(actual)
    left = torch.autograd.grad((actual * probe).sum(), variables)
    right = torch.autograd.grad((expected * probe).sum(), references)
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, **tol)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', [p[1] for p in PAIRS])
def test_ffn_delta_uses_host_read_and_write_and_last_layer_is_live(family, mode):
    model = make(family, mode)
    layer = model.layers[-1]
    with torch.no_grad():
        for branch in layer.ffn_lora:
            branch.up_projection.normal_(std=.15)
        for p in layer.controllers[1].parameters():
            p.add_(torch.randn_like(p) * .03)
    state = torch.randn(2, 6, 4, 16, dtype=torch.float64)
    result, _, trace = model._generic_layer(layer, state, torch.arange(6), None, 0, True)
    read, residual, write, _ = layer.controllers[1](trace['streams_after_attention'])
    ffn = layer.ffns['0']
    hidden = F.gelu(ffn.up(layer.ffn_norm(read)), approximate='tanh')
    W = ffn.down.weight
    expected = torch.stack([F.linear(hidden, w) for w in
                            (W, *(W + b.up_projection @ b.down_projection for b in layer.ffn_lora))], -2)
    torch.testing.assert_close(trace['ffn_outputs'], expected, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(result, residual + write[..., None] * expected, atol=1e-11, rtol=1e-9)
    ids = torch.randint(0, 41, (2, 6))
    before = model(ids).hidden.detach()
    with torch.no_grad():
        layer.ffn_lora[2].up_projection.add_(torch.randn_like(layer.ffn_lora[2].up_projection) * .2)
    assert not torch.allclose(before, model(ids).hidden)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', [p[1] for p in PAIRS])
def test_two_updates_open_all_ffn_factors_and_train_shared_ffn(family, mode):
    model = make(family, mode)
    ids, targets = torch.randint(0, 41, (2, 6)), torch.randint(0, 41, (2, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.1)
    before = model.layers[0].ffns['0'].down.weight.detach().clone()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        model.loss(ids, targets).loss.backward()
        for layer in model.layers:
            for p in layer.ffns['0'].parameters():
                assert p.requires_grad and torch.count_nonzero(p.grad) > 0
            for branch in layer.ffn_lora:
                assert torch.count_nonzero(branch.up_projection.grad) > 0
                assert bool(torch.count_nonzero(branch.down_projection.grad)) == (step > 0)
        optimizer.step()
    assert not torch.equal(before, model.layers[0].ffns['0'].down.weight)


def test_ffn_factors_pair_across_read_modes_families_and_keep_separate_namespaces():
    models = [make(f, mode) for f in FAMILIES for _, mode in PAIRS]
    other_seed = make('HC', 'o_ffn_lora', seed=23)
    first = models[0]
    for i, layer in enumerate(first.layers):
        for j, branch in enumerate(layer.ffn_lora):
            A = branch.down_projection
            assert (A.abs() <= 1 / 8).all()  # tiny FFN fan-in = 64
            assert not torch.equal(A, other_seed.layers[i].ffn_lora[j].down_projection)
            for model in models[1:]:
                assert torch.equal(A, model.layers[i].ffn_lora[j].down_projection)
            for k in range(j):
                assert not torch.equal(A, layer.ffn_lora[k].down_projection)
    assert not torch.equal(first.layers[0].ffn_lora[0].down_projection,
                           first.layers[1].ffn_lora[0].down_projection)


def test_shared_dense_ffn_is_evaluated_once_even_after_deltas_open():
    model = make('HC', 'o_ffn_lora')
    layer = model.layers[0]
    with torch.no_grad():
        for branch in layer.ffn_lora:
            branch.up_projection.normal_()
    calls = {'up': 0, 'down': 0}
    def record(name):
        def hook(*_):
            calls[name] += 1
        return hook
    handles = [getattr(layer.ffns['0'], name).register_forward_hook(record(name)) for name in calls]
    try:
        model._ffn_stream_outputs(layer, torch.randn(2, 6, 16, dtype=torch.float64))
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {'up': 1, 'down': 1}
