"""CPU formula, identity, pairing, causality/cache and optimizer recovery tests."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qstreams_attn_transfer.config import MODES, run_order as r1_order
from qstreams_attn_transfer.factorial import factorial_contrasts as r1_contrasts
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_attn_transfer_r2.config import (
    BASELINES, CELLS, FAMILIES, NEW_CONDITIONS, NEW_MODES, R1_PROTOCOL_SHA256,
    SEEDS, combined_order, marginal_contrasts, parameter_count, simple_contrasts, supplemental_order,
)
from qstreams_attn_transfer_r2.model import DepthRead, MethodDecoder, build_model, mix_depth_values, fixed_depth_sources
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import configure_numerics, optimizer_for, restore_rng, rng_state

REPO = Path(__file__).resolve().parents[2]
C = replace(ModelConfig.tiny(), layers=4)
RT = RuntimeConfig(precision='fp64', checkpoint_head=False)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    configure_numerics(19, 'cpu')


def tensor_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            tensor_tree_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            tensor_tree_equal(left, right)
    else:
        assert a == b


def nonzero_branches(model):
    """Exercise nonzero deltas/queries so cache checks cannot pass by bypassing them."""
    generator = torch.Generator().manual_seed(47)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ('.ffn_lora.' in name and name.endswith('up_projection')) or name.endswith('.query'):
                p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * .05)
            if '.side_outputs.' in name:
                p.add_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * .01)


def test_protocol_scope_and_exact_old_prefix():
    assert hashlib.sha256((REPO / 'protocol/qstreams-attn-transfer-r1.json').read_bytes()).hexdigest() == R1_PROTOCOL_SHA256
    p = json.loads((REPO / 'protocol/qstreams-attn-transfer-r2.json').read_text('utf-8'))
    assert p['run_order'] == combined_order()
    assert combined_order()[:99] == r1_order()
    assert len(combined_order()) == 126 and len(supplemental_order()) == 27
    assert len({(r['seed'], r['condition']) for r in combined_order()}) == 126
    assert len({r['condition'] for r in combined_order()}) == 42
    assert len(CELLS) == 12 and set(CELLS.values()) == set(MODES) - {'merged'} | set(NEW_MODES)
    for seed in SEEDS:
        assert len([r for r in supplemental_order() if r['seed'] == seed]) == 9
    first = [(r['family'], r['mode']) for r in supplemental_order()[:9]]
    assert [(r['family'], r['mode']) for r in supplemental_order()[9:18]] == first[::-1]
    assert [(r['family'], r['mode']) for r in supplemental_order()[18:]] == first[4:] + first[:4]
    assert p['scope']['total_targets'] == 126 * 9155 * 32 * 1024
    assert p['scope']['new_targets'] == 27 * 9155 * 32 * 1024
    assert p['budget']['new_quote'] is None and p['authorization']['new_numeric_gpu_cap_hours'] is None


def test_categorical_contrasts_rank_and_legacy_preservation():
    marginals, simple = marginal_contrasts(), simple_contrasts()
    assert len(marginals) == 11 and len(simple) == 24
    matrix = np.array([[row[m] for m in CELLS.values()] for row in marginals.values()])
    assert np.linalg.matrix_rank(matrix) == 11
    assert np.allclose(matrix.sum(axis=1), 0)
    assert len(r1_contrasts()) == 25
    for name, row in simple.items():
        assert sorted(row.values()) == [-1., 1.]
    # Exact known response surface in treatment-coded categorical variables.
    y = {mode: 5 + 2*q + 3*(o == 'lora') + 7*(o == 'full') + 11*f + 13*q*f
         for (q, o, f), mode in CELLS.items()}
    evaluate = lambda w: sum(w.get(m, 0) * y[m] for m in CELLS.values())
    assert evaluate(marginals['O_lora_shared']) == pytest.approx(3)
    assert evaluate(marginals['O_full_shared']) == pytest.approx(7)
    assert evaluate(marginals['Q*F']) == pytest.approx(13)
    assert evaluate(marginals['Q*O_full_shared*F']) == pytest.approx(0)
    assert evaluate(simple['F|Q=1,O=full']) == pytest.approx(24)
    assert evaluate(simple['O_full_lora|Q=0,F=1']) == pytest.approx(4)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_real_shape_parameter_count_and_no_compiled(family, mode):
    config = ModelConfig(layers=16)
    with torch.device('meta'):
        model = build_model(config, family, mode, runtime=RT)
    assert sum(p.numel() for p in model.parameters()) == parameter_count(config, family, mode)
    with pytest.raises(ValueError):
        build_model(C, family, mode, runtime=replace(RT, compiled=True))


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', NEW_MODES)
def test_zero_delta_function_pairing_rng_and_identity(family, mode):
    parent = 'qkv_o' if mode.startswith('qkv_') else 'o'
    torch.manual_seed(41)
    original = TransferDecoder(C, family, parent, 1001, RT, lora_rank=2)
    parent_rng = torch.get_rng_state().clone()
    torch.manual_seed(41)
    model = build_model(C, family, mode, 1001, RT, lora_rank=2)
    assert torch.equal(parent_rng, torch.get_rng_state())
    x = torch.arange(16).reshape(2, 8) % C.vocab
    torch.testing.assert_close(model(x).hidden, original(x).hidden, rtol=0, atol=0)
    paired = TransferDecoder(C, family, 'qkv_ffn_lora', 1001, RT, lora_rank=2)
    for index, layer in enumerate(model.layers):
        for side in layer.side_outputs:
            assert side.weight is not layer.output.weight
            assert torch.equal(side.weight, layer.output.weight)
        for a, b in zip(layer.ffn_lora, paired.layers[index].ffn_lora):
            assert torch.equal(a.down_projection, b.down_projection)
            assert torch.count_nonzero(a.up_projection) == 0
        for name, p in original.layers[index].named_parameters():
            assert torch.equal(p, dict(layer.named_parameters())[name])
    it = model.transfer_identity()
    assert it['attention_mode'] == mode
    assert it['output_projections'] == 4 and it['low_rank_branch_count'] == 0
    assert it['lora_rank'] is None and it['ffn_lora_rank'] == 2
    assert it['production_training_ready'] is False


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('mode', NEW_MODES)
def test_shared_ffn_dense_formula_and_two_step_opening(family, mode):
    model = build_model(C, family, mode, 1001, RT, lora_rank=2)
    layer = model.layers[-1]
    z = torch.randn(2, 3, C.width, dtype=torch.float64)
    with torch.no_grad():
        for branch in layer.ffn_lora:
            branch.up_projection.normal_()
    actual = model._ffn_stream_outputs(layer, z)
    hidden = F.gelu(layer.ffns['0'].up(z), approximate='tanh')
    main = layer.ffns['0'].down(hidden)
    expected = [main] + [F.linear(hidden, layer.ffns['0'].down.weight + b.up_projection @ b.down_projection)
                         for b in layer.ffn_lora]
    torch.testing.assert_close(actual, torch.stack(expected, -2), rtol=1e-12, atol=1e-12)
    model = build_model(C, family, mode, 1001, RT, lora_rank=2)
    counts = {'up': 0, 'down': 0}
    handles = []
    for kind in counts:
        def count_hook(_module, _inputs, _outputs, name=kind):
            counts[name] += 1
        handles.append(getattr(model.layers[-1].ffns['0'], kind).register_forward_hook(count_hook))
    x = torch.arange(16).reshape(2, 8) % C.vocab
    y = (x + 1) % C.vocab
    opt = optimizer_for(model, TrainConfig(lr=.001))
    model.loss(x, y).loss.backward()
    assert counts == {'up': 1, 'down': 1}
    for name, p in model.named_parameters():
        if '.ffn_lora.' in name:
            assert p.grad is not None
            assert (torch.count_nonzero(p.grad) == 0) == name.endswith('down_projection')
        if '.side_outputs.' in name:
            assert p.grad is not None and torch.count_nonzero(p.grad) > 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.loss(x, y).loss.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0
               for n, p in model.named_parameters() if '.ffn_lora.' in n)
    for handle in handles:
        handle.remove()


def test_attnres_read_dense_formula_gradients_and_uniform_initialization():
    read = DepthRead(8, 1e-6, device=torch.device('cpu'), dtype=torch.float64)
    sources = [torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True) for _ in range(4)]
    output, weights = read(sources)
    torch.testing.assert_close(weights, torch.full_like(weights, .25), rtol=0, atol=0)
    torch.testing.assert_close(output, sum(sources) / 4)
    with torch.no_grad():
        read.query.normal_(std=.2)
        read.key_norm.weight.uniform_(.8, 1.2)
    stack = torch.stack(sources, -2)
    scores = ((stack / (stack.square().mean(-1, keepdim=True) + 1e-6).sqrt())
              * read.key_norm.weight * read.query).sum(-1)
    reference = (scores.softmax(-1)[..., None] * stack).sum(-2)
    actual, _ = read(sources)
    torch.testing.assert_close(actual, reference)
    ga = torch.autograd.grad(actual.square().sum(), (*sources, *read.parameters()), retain_graph=True)
    gb = torch.autograd.grad(reference.square().sum(), (*sources, *read.parameters()))
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(lambda *xs: read(list(xs))[0], tuple(sources))


def test_attnres_history_coverage_and_opening():
    model = MethodDecoder(C, 'ATTNRES_FULL', 1001, RT)
    x = torch.arange(16).reshape(2, 8) % C.vocab
    traces = model(x, trace=True).traces
    for i, trace in enumerate(traces):
        assert trace['attnres_attention_weights'].shape[-1] == 2*i + 1
        assert trace['attnres_ffn_weights'].shape[-1] == 2*i + 2
    assert traces[-1]['attnres_final_weights'].shape[-1] == 2*C.layers + 1
    opt = optimizer_for(model, TrainConfig(lr=.001))
    model.loss(x, (x + 1) % C.vocab).loss.backward()
    for read in model.depth_reads:
        assert read.query.grad is not None and torch.count_nonzero(read.query.grad) > 0
        assert torch.count_nonzero(read.key_norm.weight.grad) == 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.loss(x, (x + 1) % C.vocab).loss.backward()
    for read in model.depth_reads:
        assert torch.count_nonzero(read.key_norm.weight.grad) > 0


def test_full_attnres_literal_network_and_all_parameter_gradients():
    model = MethodDecoder(C, 'ATTNRES_FULL', 1001, RT)
    nonzero_branches(model)
    x = torch.arange(16).reshape(2, 8) % C.vocab
    history = [model.embedding(x)]
    positions = torch.arange(x.shape[1])
    def literal_read(index):
        module = model.depth_reads[index]
        logits = torch.stack([((v / (v.square().mean(-1, keepdim=True) + C.norm_eps).sqrt())
                               * module.key_norm.weight * module.query).sum(-1)
                              for v in history], -1)
        weights = logits.softmax(-1)
        return sum(weights[..., j, None] * v for j, v in enumerate(history))
    for i, layer in enumerate(model.layers):
        h = history[0] if i == 0 else literal_read(2*i - 1)
        attention, _, _ = model._attention(layer, h, positions, None, 0, False)
        history.append(layer.output(attention))
        history.append(layer.ffns['0'](layer.ffn_norm(literal_read(2*i))))
    reference = model.final_norm(literal_read(2*C.layers - 1))
    actual = model(x).hidden
    torch.testing.assert_close(actual, reference, atol=2e-12, rtol=2e-12)
    ga = torch.autograd.grad(actual.square().sum(), tuple(model.parameters()))
    gb = torch.autograd.grad(reference.square().sum(), tuple(model.parameters()))
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, atol=2e-9, rtol=2e-9)


def test_depth_mix_literal_formula_and_gradient():
    q = torch.randn(1, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    keys = [torch.randn_like(q, requires_grad=True) for _ in range(3)]
    values = [torch.randn_like(q, requires_grad=True) for _ in range(3)]
    actual, weights = mix_depth_values(q, keys, values)
    expected = torch.empty_like(q)
    for head in range(2):
        for token in range(3):
            logits = torch.stack([torch.dot(q[0, head, token], k[0, head, token]) / 2 for k in keys])
            expected[0, head, token] = sum(w * v[0, head, token]
                                          for w, v in zip(logits.softmax(0), values))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    assert torch.autograd.gradcheck(lambda *xs: mix_depth_values(xs[0], list(xs[1:4]), list(xs[4:]))[0],
                                   (q, *keys, *values))


def test_depth_fixed_anchors_and_recursive_mixed_cache():
    assert fixed_depth_sources(0, 8) == ()
    assert fixed_depth_sources(1, 8) == (0,)
    assert fixed_depth_sources(7, 8) == (0,)
    assert fixed_depth_sources(8, 8) == (0,)
    assert fixed_depth_sources(9, 8) == (0, 8)
    assert fixed_depth_sources(15, 8) == (0, 8)
    assert fixed_depth_sources(16, 8) == (0, 8)
    assert fixed_depth_sources(17, 8) == (0, 8, 16)
    model = MethodDecoder(C, 'DEPTH_ATTN', 1001, RT, depth_stride=1)
    result = model(torch.arange(8).reshape(1, 8), use_cache=True, trace=True)
    for i, trace in enumerate(result.traces):
        assert trace['depth_sources'] == tuple(range(i + 1))
        keys = [result.traces[j]['current_k'] for j in range(i + 1)]
        values = [result.traces[j]['mixed_v'] for j in range(i)] + [trace['raw_v']]
        mixed, _ = mix_depth_values(trace['rotated_q'], keys, values)
        torch.testing.assert_close(mixed, trace['mixed_v'])
        torch.testing.assert_close(result.cache.layers[i].main.value, mixed)
    vanilla = Decoder(C, 'B', 1001, RT)
    first_anchor_only = MethodDecoder(C, 'DEPTH_ATTN', 1001, RT, depth_stride=8)
    x = torch.arange(8).reshape(1, 8)
    # Large stride is not a bypass: later layers still read the first anchor.
    assert not torch.allclose(first_anchor_only(x).hidden, vanilla(x).hidden)
    one_layer = replace(C, layers=1)
    singleton = MethodDecoder(one_layer, 'DEPTH_ATTN', 1001, RT, depth_stride=8)
    torch.testing.assert_close(singleton(x).hidden, Decoder(one_layer, 'B', 1001, RT)(x).hidden,
                               rtol=0, atol=0)
    assert not torch.allclose(model(x).hidden, vanilla(x).hidden)


@pytest.mark.parametrize('stride', [1, 2, 8, 64])
def test_fixed_anchors_match_public_code_list_and_incremental_paths(stride):
    # The pinned code has a list path filtering i%stride==0 and an incremental
    # buffer path updated after a stride-aligned layer completes. Both must agree.
    buffer = []
    for layer in range(33):
        public_list_path = tuple(i for i in range(layer) if i % stride == 0)
        assert fixed_depth_sources(layer, stride) == public_list_path == tuple(buffer)
        if layer % stride == 0:
            buffer.append(layer)


def test_fixed_anchors_actual_16_layer_graph_and_identity():
    config = replace(C, layers=16)
    model = MethodDecoder(config, 'DEPTH_ATTN', 1001, RT)
    result = model(torch.arange(8).reshape(1, 8), trace=True, use_cache=True)
    expected = [(0,)] + [(0, i) for i in range(1, 9)] + [(0, 8, i) for i in range(9, 16)]
    assert [t['depth_sources'] for t in result.traces] == expected
    assert [t['depth_weights'].shape[-1] for t in result.traces] == [1] + [2]*8 + [3]*7
    identity = model.method_identity()['depth_attention']
    assert identity['variant'] == 'official_code_fixed_anchors'
    assert identity['anchor_origin'] == 0 and identity['stride'] == 8
    assert identity['official_repo_revision'] == '9d7496963c780ab8c15cf03f7b8424d4d54bcca3'
    trace = result.traces[-1]
    q = trace['rotated_q']
    source_values = [result.traces[0]['mixed_v'], result.traces[8]['mixed_v'], trace['raw_v']]
    source_keys = [result.traces[0]['current_k'], result.traces[8]['current_k'], trace['current_k']]
    scores = torch.stack([(q * key).sum(-1) / (q.shape[-1] ** .5) for key in source_keys], -1)
    reference = sum(scores.softmax(-1)[..., j, None] * value for j, value in enumerate(source_values))
    torch.testing.assert_close(trace['mixed_v'], reference, rtol=1e-12, atol=1e-12)
    actual_grads = torch.autograd.grad(trace['mixed_v'].square().sum(), tuple(model.parameters()),
                                       retain_graph=True, allow_unused=True)
    reference_grads = torch.autograd.grad(reference.square().sum(), tuple(model.parameters()),
                                          allow_unused=True)
    for actual, expected_grad in zip(actual_grads, reference_grads):
        if actual is None or expected_grad is None:
            assert actual is expected_grad
        else:
            torch.testing.assert_close(actual, expected_grad, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('chunk', [1, 2, 3])
def test_causality_repetition_cache_history_and_storage(family, mode, chunk):
    model = build_model(C, family, mode, 1001, RT, lora_rank=2)
    nonzero_branches(model)
    model.eval()
    x = torch.arange(16).reshape(2, 8) % C.vocab
    with torch.no_grad():
        full = model(x, return_logits=True, use_cache=True)
        assert torch.equal(full.logits, model(x, return_logits=True).logits)
        changed = x.clone()
        changed[:, 5:] = (changed[:, 5:] + 7) % C.vocab
        torch.testing.assert_close(full.logits[:, :5], model(changed, return_logits=True).logits[:, :5],
                                   atol=2e-12, rtol=2e-12)
        outputs, cache = [], None
        for start in range(0, 8, chunk):
            old = copy.deepcopy(cache)
            result = model(x[:, start:start+chunk], cache=cache, use_cache=True, return_logits=True)
            if cache is not None:
                for before, after in zip(old.layers, cache.layers):
                    assert torch.equal(before.main.key, after.main.key)
                    assert torch.equal(before.main.value, after.main.value)
            cache = result.cache
            outputs.append(result.logits)
        torch.testing.assert_close(torch.cat(outputs, 1), full.logits, rtol=2e-10, atol=2e-10)
        for a, b in zip(cache.layers, full.cache.layers):
            torch.testing.assert_close(a.main.key, b.main.key, rtol=2e-10, atol=2e-10)
            torch.testing.assert_close(a.main.value, b.main.value, rtol=2e-10, atol=2e-10)
        assert sum(kv.main.key.numel() + kv.main.value.numel() for kv in cache.layers) == C.layers * 2 * 2 * 8 * C.width


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_cpu_full_optimizer_rng_roundtrip_next_update(family, mode):
    model = build_model(C, family, mode, 1001, RT, lora_rank=2)
    opt = optimizer_for(model, TrainConfig(lr=.001))
    x = torch.arange(16).reshape(2, 8) % C.vocab
    y = (x + 1) % C.vocab
    def step(m, o):
        o.zero_grad(set_to_none=True)
        loss = m.loss(x, y).loss
        loss.backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters())
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        o.step()
        return loss.detach()
    step(model, opt)
    state = {'model': model.state_dict(), 'adamw': opt.state_dict(), 'rng': rng_state(),
             'cursor': 1, 'scheduler': {'next_step': 1, 'lr': .001}}
    stream = io.BytesIO()
    torch.save(state, stream)
    expected_draws = (random.random(), np.random.random(), torch.rand(3))
    expected_loss = step(model, opt)
    clone = build_model(C, family, mode, 1001, RT, lora_rank=2)
    restored_opt = optimizer_for(clone, TrainConfig(lr=.001))
    stream.seek(0)
    saved = torch.load(stream, weights_only=False)
    clone.load_state_dict(saved['model'], strict=True)
    restored_opt.load_state_dict(saved['adamw'])
    restore_rng(saved['rng'])
    tensor_tree_equal(expected_draws, (random.random(), np.random.random(), torch.rand(3)))
    assert saved['cursor'] == saved['scheduler']['next_step'] == 1
    assert torch.equal(expected_loss, step(clone, restored_opt))
    tensor_tree_equal(model.state_dict(), clone.state_dict())
    tensor_tree_equal(opt.state_dict(), restored_opt.state_dict())


@pytest.mark.parametrize('family', BASELINES)
def test_baselines_have_no_factorial_branches_and_shared_weight_pairing(family):
    model = MethodDecoder(C, family, 1001, RT)
    vanilla = Decoder(C, 'B', 1001, RT)
    identity = model.method_identity()
    assert identity['family'] == family and identity['factorial_interventions'] is False
    assert identity['production_training_ready'] is False
    assert not any('.ffn_lora.' in n or '.output_lora.' in n or '.side_outputs.' in n
                   for n, _ in model.named_parameters())
    for a, b in zip(model.layers, vanilla.layers):
        assert torch.equal(a.qkv.weight, b.qkv.weight)
        assert torch.equal(a.output.weight, b.output.weight)
        assert torch.equal(a.ffns['0'].up.weight, b.ffns['0'].up.weight)
        assert torch.equal(a.ffns['0'].down.weight, b.ffns['0'].down.weight)
    if family == 'MUDD':
        original = Decoder(C, 'MUDD', 1001, RT)
        tensor_tree_equal(model.state_dict(), original.state_dict())
        x = torch.arange(8).reshape(1, 8)
        assert torch.equal(model(x).hidden, original(x).hidden)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_bf16_trunk_fp32_residual_head_and_finite_gradient(family, mode):
    model = build_model(C, family, mode, 1001, replace(RT, precision='bf16'), lora_rank=2)
    x = torch.arange(8).reshape(1, 8)
    result = model(x, return_logits=True)
    assert result.hidden.dtype == torch.float32 and result.logits.dtype == torch.float32
    model.loss(x, (x + 1) % C.vocab).loss.backward()
    assert all(p.dtype == torch.float32 and p.grad is not None and bool(torch.isfinite(p.grad).all())
               for p in model.parameters())
