"""Independent formulas and task-gradient topology for the three R5 controls."""
import copy
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qstreams_attn_transfer_r3.model import JointFFNDecoder
from qstreams_attn_transfer_r4.config import combined_order as old_order
from qstreams_attn_transfer_r4.model import MainReadoutJointFFNDecoder
from qstreams_attn_transfer_r5.config import (
    INDEPENDENT, SINGLE, NEW_CONDITIONS, R4_PROTOCOL_SHA256, additional_order,
    combined_order, gradient_contract, parameter_count, planned_contrasts,
)
from qstreams_attn_transfer_r5.model import (
    FourIndependentFFN, IndependentFFNDecoder, MatchedSingleDecoder, build_model,
)
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig, namespace_seed
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import (
    checkpoint_state, configure_numerics, optimizer_for, restore_training, rng_state, train_step,
)

REPO = Path(__file__).resolve().parents[2]
C = ModelConfig.tiny()
RT = RuntimeConfig(precision='fp64', checkpoint_head=False)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    configure_numerics(37, 'cpu')


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: equal_tree(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b): equal_tree(x, y)
    else:
        assert a == b


def inputs():
    x = torch.arange(16).reshape(2, 8) % C.vocab
    return x, (x+1) % C.vocab


def rms(x, norm):
    return x*(x.square().mean(-1, keepdim=True)+norm.eps).rsqrt()*norm.weight


def rope_literal(x, theta):
    t, d = x.shape[-2:]
    angles = torch.arange(t, dtype=x.dtype)[:, None]*theta**(-torch.arange(0, d, 2, dtype=x.dtype)/d)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*angles.cos()-b*angles.sin(), a*angles.sin()+b*angles.cos()), -1).flatten(-2)


def literal_network(m, ids):
    d, single = m.config.width, isinstance(m, MatchedSingleDecoder)
    h = F.embedding(ids, m.embedding.weight)
    if not single: h = [h]*4
    for layer in m.layers:
        reads = [rms(h, layer.attention_norm)]*3 if single else [rms(h[j], layer.attention_norm) for j in (1, 2, 3)]
        q, k, v = [F.linear(reads[j], layer.qkv.weight[j*d:(j+1)*d])
                   .reshape(*ids.shape, m.config.heads, d//m.config.heads).transpose(1, 2) for j in range(3)]
        q, k = rope_literal(q, m.config.rope_theta), rope_literal(k, m.config.rope_theta)
        scores = q @ k.transpose(-1, -2)/math.sqrt(d//m.config.heads)
        mask = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool).tril()
        a = (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v).transpose(1, 2).flatten(-2)
        if single:
            after = h+F.linear(a, layer.output.weight)
            z = F.gelu(F.linear(rms(after, layer.ffn_norm), layer.ffns['0'].up.weight), approximate='tanh')
            h = after+F.linear(z, layer.ffns['0'].down.weight)
        else:
            after = [h[j]+F.linear(a, out.weight) for j, out in enumerate((layer.output, *layer.side_outputs))]
            hidden = [F.gelu(F.linear(rms(after[j], layer.ffn_norm),
                                     layer.joint_ffn.read.weight[:, j*d:(j+1)*d]), approximate='tanh') for j in range(4)]
            h = [after[j]+F.linear(hidden[j], layer.joint_ffn.write.weight[j*d:(j+1)*d]) for j in range(4)]
    read = h if single else (h[0] if m.readout == 'main' else sum(h))
    return rms(read, m.final_norm)


def block_gradients(m):
    """Enumerate all attention/FFN blocks without using the identity contract."""
    d = m.config.width
    for i, layer in enumerate(m.layers):
        if isinstance(m, MatchedSingleDecoder):
            for part, p in [('qkv', layer.qkv.weight), ('output', layer.output.weight),
                            ('ffn_up', layer.ffns['0'].up.weight), ('ffn_down', layer.ffns['0'].down.weight)]:
                yield i, part, 0, p.grad
        else:
            for j, out in enumerate((layer.output, *layer.side_outputs)):
                yield i, 'attention_output', j, out.weight.grad
            for part, axis in [('read', 1), ('write', 0)]:
                for j, g in enumerate(getattr(layer.joint_ffn, part).weight.grad.split(d, axis)):
                    yield i, part, j, g


def test_scope_exact132_prefix_and_balanced_new9_order():
    old_path = REPO/'protocol/qstreams-attn-transfer-r4.json'
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == R4_PROTOCOL_SHA256
    old, new = [json.loads(p.read_text('utf-8')) for p in (old_path, REPO/'protocol/qstreams-attn-transfer-r5.json')]
    assert combined_order()[:132] == old_order() == old['run_order']
    assert new['run_order'] == combined_order() and new['additional_order'] == additional_order()
    assert len(new['run_order']) == len({(r['seed'], r['condition']) for r in new['run_order']}) == 141
    assert len({r['condition'] for r in new['run_order']}) == 47
    for seed, expected in [(1001, NEW_CONDITIONS), (2002, NEW_CONDITIONS[::-1]),
                           (3003, NEW_CONDITIONS[1:]+NEW_CONDITIONS[:1])]:
        assert [(r['family'], r['mode']) for r in additional_order() if r['seed'] == seed] == list(expected)
    assert new['scope']['pending_supplement_runs'] == 42
    assert new['scope']['total_targets'] == 141*9155*32*1024
    assert new['scope']['pending_targets'] == 42*9155*32*1024
    assert len(new['qualification_and_stops']['new_candidates']) == 14
    assert new['qualification_and_stops']['new_candidates'][:-3] == old['qualification_and_stops']['new_candidates']
    for k, v in old['shared_recipe'].items():
        if k not in ('kind', 'ffn'): assert new['shared_recipe'][k] == v
    for key in ('numeric', 'allocated_gib', 'reserved_gib', 'micro_batch', 'candidate_watchdog_s',
                'full_dev_watchdog_s', 'no_inherited_F1_CE1_EA1', 'failure_policy'):
        assert new['qualification_and_stops'][key] == old['qualification_and_stops'][key]
    assert new['statistics']['previous_statistics_preserved'] == old['statistics']
    assert new['budget']['anchor'] == old['budget']['anchor']
    assert new['authorization']['new_numeric_gpu_cap_hours'] is new['budget']['new_quote'] is None


def test_six_contrasts_direction_and_synthetic_interaction():
    p = json.loads((REPO/'protocol/qstreams-attn-transfer-r5.json').read_text('utf-8'))
    cs = planned_contrasts()
    assert p['statistics']['new_contrasts'] == cs and len(cs) == 6
    values = {'JOINT_FFN_qkv_o_bottleneck': 2., 'JOINT_FFN_qkv_o_bottleneck_main': 1.8,
              'INDEPENDENT_FFN_qkv_o_independent': 2.3, 'INDEPENDENT_FFN_qkv_o_independent_main': 2.2,
              'SINGLE_MATCHED_ffn_5p5d': 2.4}
    expected = [-.3, -.4, -.4, -.6, -.1, -.1]
    for (name, weights), value in zip(cs.items(), expected):
        assert sum(weights.values()) == 0
        assert math.isclose(sum(values[k]*w for k, w in weights.items()), value, abs_tol=1e-14), name


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('layers,width,vocab', [(1, 8, 23), (3, 16, 41), (16, 256, 32000)])
def test_actual_parameters_all_layers_and_no_pruning(family, mode, layers, width, vocab):
    c = replace(C, layers=layers, width=width, vocab=vocab)
    with torch.device('meta'):
        m = build_model(c, family, mode)
        joint = JointFFNDecoder(c)
    actual = sum(p.numel() for p in m.parameters())
    assert actual == sum(p.numel() for p in joint.parameters()) == parameter_count(c, family, mode)
    assert actual == vocab*width+layers*(15*width**2+2*width)+width
    assert all(p.requires_grad for p in m.parameters())
    if family == SINGLE:
        assert all(layer.ffns['0'].up.out_features == 11*width//2 for layer in m.layers)
        assert actual-c.parameters('B_FULL') == 3*width**2
        assert not any('side_outputs' in n or 'joint_ffn' in n for n, _ in m.named_parameters())
    else:
        assert all(len(layer.side_outputs) == 3 for layer in m.layers)
        assert all(isinstance(layer.joint_ffn, FourIndependentFFN) for layer in m.layers)
        assert all(sum(p.numel() for p in layer.joint_ffn.parameters()) == 8*width**2 for layer in m.layers)
    if width == 256: assert actual == 23929088


@pytest.mark.parametrize('seed', [1001, 2002, 3003])
def test_private_rng_and_exact_common_initialization_pairing(seed):
    before = rng_state()
    models = [build_model(C, f, mode, seed, RT) for f, mode in NEW_CONDITIONS]
    equal_tree(before, rng_state())
    reference = JointFFNDecoder(C, seed, RT)
    equal_tree(models[0].state_dict(), models[1].state_dict())
    for m in models:
        assert torch.equal(m.embedding.weight, reference.embedding.weight)
        assert torch.equal(m.final_norm.weight, reference.final_norm.weight)
        for a, b in zip(m.layers, reference.layers):
            for name in ('qkv', 'output', 'attention_norm', 'ffn_norm'):
                assert torch.equal(getattr(a, name).weight, getattr(b, name).weight)
            if isinstance(m, IndependentFFNDecoder):
                for x, y in zip(a.side_outputs, b.side_outputs): assert torch.equal(x.weight, y.weight)
                assert torch.equal(a.joint_ffn.read.weight, b.joint_ffn.read.weight*2)
                assert torch.equal(a.joint_ffn.write.weight, b.joint_ffn.write.weight)
        assert not m.method_identity()['production_training_ready']
    single = models[-1]
    for i, layer in enumerate(single.layers):
        for which in ('up', 'down'):
            p = getattr(layer.ffns['0'], which).weight
            gen = torch.Generator().manual_seed(namespace_seed(seed, f'layers.{i}.matched_ffn.{which}'))
            expected = torch.randn(p.shape, generator=gen)*C.init_std
            if which == 'down': expected = expected/math.sqrt(2*C.layers)*math.sqrt(8/11)
            assert torch.equal(p, expected.double())
            assert torch.count_nonzero(p) == p.numel()


def test_four_independent_dense_formula_gradient_and_no_cross_stream_dependency():
    m = FourIndependentFFN(8).double()
    x = torch.randn(2, 3, 4, 8, dtype=torch.float64, requires_grad=True)
    a = m(x)
    expected = []
    for j in range(4):
        z = (x[..., j, :] @ m.read.weight[:, j*8:(j+1)*8].T)
        expected.append(F.gelu(z, approximate='tanh') @ m.write.weight[j*8:(j+1)*8].T)
    b = torch.stack(expected, -2)
    assert torch.equal(a, b)
    probe = torch.randn_like(a)
    ga = torch.autograd.grad((a*probe).sum(), (x, *m.parameters()), retain_graph=True)
    gb = torch.autograd.grad((b*probe).sum(), (x, *m.parameters()), retain_graph=True)
    for left, right in zip(ga, gb): torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)
    for j in range(4):
        dx = torch.autograd.grad(a[..., j, :].sum(), x, retain_graph=True)[0]
        assert torch.count_nonzero(dx[..., j, :]) > 0
        assert all(torch.count_nonzero(dx[..., k, :]) == 0 for k in range(4) if k != j)
    with pytest.raises(ValueError): m(torch.zeros(2, 3, 8, dtype=torch.float64))


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_literal_whole_network_logits_loss_and_all_gradients(family, mode):
    m = build_model(C, family, mode, 1001, RT)
    ids, targets = inputs()
    a, b = m(ids).hidden, literal_network(m, ids)
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
    loss1 = m.loss(ids, targets).loss
    loss2 = F.cross_entropy(F.linear(b, m.embedding.weight).flatten(0, 1), targets.flatten())
    torch.testing.assert_close(loss1, loss2, rtol=1e-12, atol=1e-12)
    named = tuple(m.named_parameters())
    ga = torch.autograd.grad(loss1, tuple(p for _, p in named), retain_graph=True)
    gb = torch.autograd.grad(loss2, tuple(p for _, p in named), allow_unused=True)
    # The literal list-based graph omits last-layer side outputs when only H0
    # is read. The production stack computes them and yields explicit zeros.
    expected_unused = ({f'layers.{C.layers-1}.side_outputs.{j}.weight' for j in range(3)}
                       if mode == 'qkv_o_independent_main' else set())
    actual_unused = set()
    for (name, p), left, right in zip(named, ga, gb):
        if right is None:
            assert name in expected_unused
            actual_unused.add(name)
            assert torch.count_nonzero(left) == 0
            right = torch.zeros_like(p)
        torch.testing.assert_close(left, right, rtol=2e-9, atol=2e-9)
    assert actual_unused == expected_unused


def test_readout_only_change_for_independent_models_and_exact_old_loop_reuse():
    summed, main = [build_model(C, *choice, 1001, RT) for choice in NEW_CONDITIONS[:2]]
    ids, _ = inputs()
    a, b = summed(ids, trace=True), main(ids, trace=True)
    equal_tree(a.traces, b.traces)
    assert torch.equal(a.hidden, summed.final_norm(a.traces[-1]['streams_after'].sum(-2)))
    assert torch.equal(b.hidden, main.final_norm(b.traces[-1]['streams_after'][..., 0, :]))
    assert torch.equal(a.hidden, JointFFNDecoder._run(summed, ids, None, False, False)[0])
    assert torch.equal(b.hidden, MainReadoutJointFFNDecoder._run(main, ids, None, False, False)[0])
    assert MatchedSingleDecoder._run is Decoder._run


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_block_task_gradients_exact_zero_contract_and_optimizer_decay(family, mode, precision):
    m = build_model(C, family, mode, 1001, replace(RT, precision=precision))
    opt = optimizer_for(m, TrainConfig(lr=.001))
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    m.loss(*inputs()).loss.backward()
    for p in m.parameters(): assert p.grad is not None and bool(torch.isfinite(p.grad).all())
    zeros = []
    for i, part, slot, g in block_gradients(m):
        expected_zero = family == INDEPENDENT and mode.endswith('_main') and i == C.layers-1 and slot > 0
        assert (torch.count_nonzero(g) == 0).item() == expected_zero, (i, part, slot)
        if expected_zero: zeros.append((i, part, slot))
    assert len(zeros) == (9 if mode.endswith('_main') else 0)
    for layer in m.layers: assert torch.count_nonzero(layer.qkv.weight.grad) > 0
    if family == SINGLE:
        for layer in m.layers:
            assert bool((layer.ffns['0'].up.weight.grad.norm(dim=1) > 0).all())
            assert bool((layer.ffns['0'].down.weight.grad.norm(dim=0) > 0).all())
    contract = gradient_contract(C, family, mode)
    assert m.method_identity()['gradient_contract'] == contract
    opt.step()
    current = dict(m.named_parameters())
    for span in contract['expected_zero_task_gradient_slices']:
        p, axis = current[span['parameter']], span['axis']
        index = [slice(None), slice(None)]; index[axis] = slice(span['start'], span['stop']); index = tuple(index)
        assert torch.equal(p.detach()[index], before[span['parameter']][index]*(1-.001*.1))
        assert torch.count_nonzero(opt.state[p]['exp_avg'][index]) == 0
        assert torch.count_nonzero(opt.state[p]['exp_avg_sq'][index]) == 0
        assert not torch.equal(p.detach()[index], before[span['parameter']][index])
    out = m(inputs()[0], return_logits=True, trace=True)
    dtype = torch.float64 if precision == 'fp64' else torch.float32
    assert out.hidden.dtype == out.logits.dtype == dtype
    assert all(t['streams_after'].dtype == dtype for t in out.traces)


def test_counterfactual_final_side_components_inactive_only_for_independent_main():
    main = IndependentFFNDecoder(C, 1001, RT, readout='main')
    summed = IndependentFFNDecoder(C, 1001, RT)
    ids, _ = inputs()
    with torch.no_grad():
        a, b = main(ids, return_logits=True).logits, summed(ids, return_logits=True).logits
        for kind in ('attention', 'read', 'write'):
            for slot in (1, 2, 3):
                ma, su = copy.deepcopy(main), copy.deepcopy(summed)
                noise = torch.randn(C.width, C.width, dtype=torch.float64)*.1
                for m in (ma, su):
                    layer = m.layers[-1]
                    target = (layer.side_outputs[slot-1].weight if kind == 'attention' else
                              layer.joint_ffn.read.weight[:, slot*C.width:(slot+1)*C.width] if kind == 'read' else
                              layer.joint_ffn.write.weight[slot*C.width:(slot+1)*C.width])
                    target.add_(noise)
                assert torch.equal(ma(ids, return_logits=True).logits, a)
                assert (su(ids, return_logits=True).logits-b).abs().max() > 1e-10
        for slot in (1, 2, 3):
            m = copy.deepcopy(main)
            m.layers[0].joint_ffn.write.weight[slot*C.width:(slot+1)*C.width].add_(torch.randn(C.width, C.width)*.1)
            assert (m(ids, return_logits=True).logits-a).abs().max() > 1e-10


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('chunk', [1, 4])
def test_cache_history_causality_and_repeat(family, mode, chunk):
    m = build_model(C, family, mode, 1001, RT).eval()
    x, _ = inputs()
    with torch.no_grad():
        full = m(x, return_logits=True, use_cache=True)
        assert torch.equal(full.logits, m(x, return_logits=True).logits)
        y = x.clone(); y[:, 4:] = (y[:, 4:]+3) % C.vocab
        assert torch.equal(full.logits[:, :4], m(y, return_logits=True).logits[:, :4])
        cache, pieces = None, []
        for start in range(0, 8, chunk):
            old = copy.deepcopy(cache)
            out = m(x[:, start:start+chunk], cache=cache, use_cache=True, return_logits=True)
            if old is not None:
                for a, b in zip(cache.layers, old.layers):
                    assert torch.equal(a.main.key, b.main.key) and torch.equal(a.main.value, b.main.value)
            pieces.append(out.logits); cache = out.cache
        torch.testing.assert_close(torch.cat(pieces, 1), full.logits, rtol=2e-10, atol=2e-10)
        for a, b in zip(cache.layers, full.cache.layers):
            torch.testing.assert_close(a.main.key, b.main.key, rtol=2e-10, atol=2e-10)
            torch.testing.assert_close(a.main.value, b.main.value, rtol=2e-10, atol=2e-10)
        with pytest.raises(ValueError): m(x[:, :1], cache=cache)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('micro', [1, 2])
def test_complete_cpu_checkpoint_recovery_and_wrong_family_or_readout_rejected(family, mode, micro):
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    rt = replace(RT, micro_batch=micro)
    m = build_model(C, family, mode, 1001, rt)
    opt = optimizer_for(m, cfg)
    class SyntheticCursor:
        def __init__(self): self.consumed = 0
        def state_dict(self): return {'consumed_batches': self.consumed, 'fixture': 'synthetic-no-dataset'}
        def restore(self, value): self.consumed = value['consumed_batches']
        def next(self):
            x = (torch.arange(16).reshape(2, 8)+self.consumed*7) % C.vocab
            self.consumed += 1
            return x, (x+1) % C.vocab
    stream = SyntheticCursor()
    identity = {'train': asdict(cfg), 'architecture': m.method_identity(), 'CPU_fixture_only': True}
    train_step(m, opt, *stream.next(), cfg, 0)
    state = checkpoint_state(m, opt, stream, 1, identity, .1)
    buffer = io.BytesIO(); torch.save(state, buffer)
    draws = (random.random(), np.random.random(), torch.rand(3))
    expected = train_step(m, opt, *stream.next(), cfg, 1)
    restored, cursor = build_model(C, family, mode, 1001, rt), SyntheticCursor()
    new_opt = optimizer_for(restored, cfg)
    buffer.seek(0); saved = torch.load(buffer, weights_only=False)
    assert restore_training(saved, restored, new_opt, cursor, identity) == (1, .1)
    equal_tree(draws, (random.random(), np.random.random(), torch.rand(3)))
    assert expected == train_step(restored, new_opt, *cursor.next(), cfg, 1)
    equal_tree(m.state_dict(), restored.state_dict())
    equal_tree(opt.state_dict(), new_opt.state_dict())
    assert stream.state_dict() == cursor.state_dict()
    for other in NEW_CONDITIONS:
        if other == (family, mode): continue
        wrong = {**identity, 'architecture': build_model(C, *other, 1001, rt).method_identity()}
        with pytest.raises(RuntimeError): restore_training(saved, restored, new_opt, cursor, wrong)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_checkpointed_head_exact_loss_and_gradient(family, mode):
    a = build_model(C, family, mode, 1001, replace(RT, checkpoint_head=True, output_chunk=3))
    b = build_model(C, family, mode, 1001, replace(RT, checkpoint_head=False, output_chunk=3))
    la, lb = a.loss(*inputs()).loss, b.loss(*inputs()).loss
    assert torch.equal(la, lb)
    la.backward(); lb.backward()
    for p, q in zip(a.parameters(), b.parameters()): assert torch.equal(p.grad, q.grad)


def test_unsupported_choices_and_execution_rejected():
    with pytest.raises(ValueError): build_model(C, SINGLE, 'base')
    with pytest.raises(ValueError): IndependentFFNDecoder(C, readout='merged')
    for family, mode in NEW_CONDITIONS:
        for kwargs in ({'compiled': True}, {'prefetch': 1}, {'head_precision': 'bf16'}):
            with pytest.raises(ValueError): build_model(C, family, mode, runtime=replace(RT, **kwargs))
