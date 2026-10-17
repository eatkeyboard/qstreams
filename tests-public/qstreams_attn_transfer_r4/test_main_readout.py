"""Readout isolation, independent formula, live/dead blocks and CPU recovery."""
import ast
import copy
from dataclasses import asdict, replace
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import random
import textwrap

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qstreams_attn_transfer_r3.config import combined_order as old_order
from qstreams_attn_transfer_r3.model import JointFFNDecoder
from qstreams_attn_transfer_r4.config import (
    CONDITION, R3_PROTOCOL_SHA256, additional_order, combined_order, parameter_count,
    planned_comparisons, readout_gradient_contract,
)
from qstreams_attn_transfer_r4.model import MainReadoutJointFFNDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import (
    checkpoint_state, configure_numerics, optimizer_for, restore_training, rng_state, train_step,
)

REPO = Path(__file__).resolve().parents[2]
C = replace(ModelConfig.tiny(), layers=3)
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
        for left, right in zip(a, b): equal_tree(left, right)
    else:
        assert a == b


def inputs(c=C):
    x = torch.arange(16).reshape(2, 8) % c.vocab
    return x, (x+1) % c.vocab


def literal_rms(x, norm):
    return x / (x.square().mean(-1, keepdim=True)+norm.eps).sqrt()*norm.weight


def literal_rope(x, theta):
    t, d = x.shape[-2:]
    angle = torch.arange(t, dtype=x.dtype)[:, None] * theta**(-torch.arange(0, d, 2, dtype=x.dtype)/d)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()), -1).flatten(-2)


def literal_main_network(model, ids):
    d = model.config.width
    h = [F.embedding(ids, model.embedding.weight)]*4
    for layer in model.layers:
        q, k, v = [F.linear(literal_rms(h[j+1], layer.attention_norm),
                           layer.qkv.weight[j*d:(j+1)*d])
                   .reshape(*ids.shape, model.config.heads, d//model.config.heads).transpose(1, 2)
                   for j in range(3)]
        q, k = literal_rope(q, model.config.rope_theta), literal_rope(k, model.config.rope_theta)
        score = q @ k.transpose(-1, -2) / math.sqrt(d//model.config.heads)
        mask = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool).tril()
        a = (score.masked_fill(~mask, -torch.inf).softmax(-1) @ v).transpose(1, 2).flatten(-2)
        after = [h[i] + F.linear(a, out.weight) for i, out in enumerate((layer.output, *layer.side_outputs))]
        z = F.gelu(sum(F.linear(literal_rms(after[j], layer.ffn_norm),
                               layer.joint_ffn.read.weight[:, j*d:(j+1)*d])
                       for j in range(4)), approximate='tanh')
        h = [after[i]+F.linear(z, layer.joint_ffn.write.weight[i*d:(i+1)*d]) for i in range(4)]
    return literal_rms(h[0], model.final_norm)


def test_protocol_exact_prefix_counts_recipe_limits_and_single_comparison():
    prior = REPO/'protocol/qstreams-attn-transfer-r3.json'
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == R3_PROTOCOL_SHA256
    old = json.loads(prior.read_text('utf-8'))
    p = json.loads((REPO/'protocol/qstreams-attn-transfer-r4.json').read_text('utf-8'))
    assert combined_order()[:129] == old['run_order'] == old_order()
    assert p['run_order'] == combined_order() and p['additional_order'] == additional_order()
    assert len(p['run_order']) == len({(r['seed'], r['condition']) for r in p['run_order']}) == 132
    assert len({r['condition'] for r in p['run_order']}) == 44
    assert [r['seed'] for r in additional_order()] == [1001, 2002, 3003]
    assert all(r['condition'] == CONDITION for r in additional_order())
    assert p['scope']['total_targets'] == 132*9155*32*1024
    assert p['scope']['pending_targets'] == 33*9155*32*1024
    assert p['shared_recipe'] == old['shared_recipe']
    for field in ('numeric', 'allocated_gib', 'reserved_gib', 'micro_batch',
                  'candidate_watchdog_s', 'full_dev_watchdog_s', 'failure_policy'):
        assert p['qualification_and_stops'][field] == old['qualification_and_stops'][field]
    assert p['qualification_and_stops']['new_candidates'][:-1] == old['qualification_and_stops']['new_candidates']
    assert len(p['qualification_and_stops']['new_candidates']) == 11
    assert p['statistics']['new_comparisons'] == planned_comparisons()
    assert len(planned_comparisons()) == 1
    assert p['statistics']['preserve_r3_six_comparisons'] == old['statistics']['new_comparisons']
    assert p['budget']['anchor'] == old['budget']['anchor']
    assert p['budget']['new_quote'] is p['authorization']['new_numeric_gpu_cap_hours'] is None
    assert p['architecture']['readout_gradient_contract'] == readout_gradient_contract(ModelConfig(layers=16))


def test_forward_ast_diff_is_only_final_read_and_initializer_is_inherited():
    def tree(method): return ast.parse(textwrap.dedent(inspect.getsource(method)))
    old, new = tree(JointFFNDecoder._run), tree(MainReadoutJointFFNDecoder._run)
    matches = [n for n in ast.walk(new) if isinstance(n, ast.Assign)
               and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
               and n.targets[0].id == 'hidden']
    assert len(matches) == 1
    actual = ast.dump(matches[0].value, include_attributes=False)
    assert actual == ast.dump(ast.parse('self.final_norm(h[..., 0, :])', mode='eval').body)
    matches[0].value = ast.parse('self.final_norm(h.sum(-2))', mode='eval').body
    assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
    assert MainReadoutJointFFNDecoder.__init__ is JointFFNDecoder.__init__
    assert MainReadoutJointFFNDecoder._initialize_joint is JointFFNDecoder._initialize_joint


@pytest.mark.parametrize('seed', [1001, 2002, 3003])
def test_initial_weights_parameter_names_and_rng_exactly_paired(seed):
    before = rng_state()
    main = MainReadoutJointFFNDecoder(C, seed, RT)
    equal_tree(before, rng_state())
    summed = JointFFNDecoder(C, seed, RT)
    equal_tree(before, rng_state())
    equal_tree(main.state_dict(), summed.state_dict())
    assert list(dict(main.named_parameters())) == list(dict(summed.named_parameters()))
    a, b = main.method_identity(), summed.method_identity()
    assert a['mode'] != b['mode'] and a['final_read'] != b['final_read']
    assert a.pop('readout_gradient_contract') == readout_gradient_contract(C)
    for key in ('version', 'mode', 'final_read'): a.pop(key); b.pop(key)
    assert a == b and a['production_training_ready'] is False


@pytest.mark.parametrize('layers,width,vocab', [(1, 8, 23), (3, 16, 41), (16, 256, 32000)])
def test_all_parameters_retained_including_inactive_final_rows(layers, width, vocab):
    c = replace(C, layers=layers, width=width, vocab=vocab)
    with torch.device('meta'):
        model, ref = MainReadoutJointFFNDecoder(c), JointFFNDecoder(c)
    expected = vocab*width + layers*(15*width*width+2*width) + width
    assert sum(p.numel() for p in model.parameters()) == parameter_count(c) == expected
    assert {n: p.shape for n, p in model.named_parameters()} == {n: p.shape for n, p in ref.named_parameters()}
    assert model.layers[-1].joint_ffn.write.weight.shape == (4*width, width)
    assert all(p.requires_grad for p in model.parameters())
    contract = model.method_identity()['readout_gradient_contract']['expected_zero_task_gradient']
    assert contract['parameters'] == model.layers[-1].joint_ffn.write.weight[width:].numel() == 3*width**2
    if width == 256: assert expected == 23929088 and contract['parameters'] == 196608


@pytest.mark.parametrize('layers', [1, 3])
def test_layer_traces_and_cache_identical_but_readouts_differ(layers):
    c = replace(C, layers=layers)
    main, summed = MainReadoutJointFFNDecoder(c, 1001, RT), JointFFNDecoder(c, 1001, RT)
    ids, _ = inputs(c)
    a, b = main(ids, trace=True, use_cache=True), summed(ids, trace=True, use_cache=True)
    equal_tree(a.traces, b.traces)
    for x, y in zip(a.cache.layers, b.cache.layers):
        assert torch.equal(x.main.key, y.main.key) and torch.equal(x.main.value, y.main.value)
    assert torch.equal(a.hidden, main.final_norm(a.traces[-1]['streams_after'][..., 0, :]))
    assert torch.equal(b.hidden, summed.final_norm(b.traces[-1]['streams_after'].sum(-2)))
    assert not torch.equal(a.hidden, b.hidden)


def test_literal_network_outputs_and_all_parameter_gradients():
    m = MainReadoutJointFFNDecoder(C, 1001, RT)
    with torch.no_grad():
        for layer in m.layers:
            for side in layer.side_outputs: side.weight.add_(torch.randn_like(side.weight)*.01)
    ids, _ = inputs()
    a, b = m(ids).hidden, literal_main_network(m, ids)
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
    weight = torch.randn_like(a)
    ga = torch.autograd.grad((a*weight).sum(), tuple(m.parameters()), retain_graph=True)
    gb = torch.autograd.grad((b*weight).sum(), tuple(m.parameters()))
    for x, y in zip(ga, gb): torch.testing.assert_close(x, y, rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize('layers', [1, 3])
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_live_and_expected_zero_blocks_and_decay_is_not_opening(layers, precision):
    c = replace(C, layers=layers)
    model = MainReadoutJointFFNDecoder(c, 1001, replace(RT, precision=precision))
    opt = optimizer_for(model, TrainConfig(lr=.001))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.loss(*inputs(c)).loss.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    for i, layer in enumerate(model.layers):
        for out in (layer.output, *layer.side_outputs): assert torch.count_nonzero(out.weight.grad) > 0
        for g in layer.joint_ffn.read.weight.grad.split(c.width, 1): assert torch.count_nonzero(g) > 0
        for j, g in enumerate(layer.joint_ffn.write.weight.grad.split(c.width, 0)):
            assert (torch.count_nonzero(g) == 0).item() == (i == layers-1 and j > 0)
    dead = model.layers[-1].joint_ffn.write.weight
    old_dead = dead.detach()[c.width:].clone()
    opt.step()
    torch.testing.assert_close(dead[c.width:], old_dead*(1-.001*.1), rtol=0, atol=0)
    assert torch.count_nonzero(opt.state[dead]['exp_avg'][c.width:]) == 0
    assert torch.count_nonzero(opt.state[dead]['exp_avg_sq'][c.width:]) == 0
    assert not torch.equal(dead[c.width:], old_dead)
    for n, p in model.named_parameters():
        if 'side_outputs' in n or '.joint_ffn.' in n or n.endswith('.output.weight'):
            assert not torch.equal(p, before[n])
    out = model(inputs(c)[0], return_logits=True, trace=True)
    dtype = torch.float64 if precision == 'fp64' else torch.float32
    assert out.hidden.dtype == out.logits.dtype == dtype
    assert all(t['streams_after'].dtype == dtype for t in out.traces)


def test_counterfactual_last_ffn_side_rows_affect_sum_only():
    main, summed = MainReadoutJointFFNDecoder(C, 1001, RT), JointFFNDecoder(C, 1001, RT)
    ids, _ = inputs()
    with torch.no_grad():
        a, b = main(ids, return_logits=True).logits, summed(ids, return_logits=True).logits
        for slot in (1, 2, 3):
            ma, su = copy.deepcopy(main), copy.deepcopy(summed)
            noise = torch.randn(C.width, C.width, dtype=torch.float64)*.1
            for m in (ma, su):
                m.layers[-1].joint_ffn.write.weight[slot*C.width:(slot+1)*C.width].add_(noise)
            assert torch.equal(ma(ids, return_logits=True).logits, a)
            assert (su(ids, return_logits=True).logits-b).abs().max() > 1e-10


def test_counterfactual_last_attention_and_earlier_ffn_side_outputs_remain_live():
    main = MainReadoutJointFFNDecoder(C, 1001, RT)
    ids, _ = inputs()
    with torch.no_grad():
        ref = main(ids, return_logits=True).logits
        for slot in (1, 2, 3):
            attn, ffn = copy.deepcopy(main), copy.deepcopy(main)
            attn.layers[-1].side_outputs[slot-1].weight.add_(torch.randn(C.width, C.width)*.1)
            ffn.layers[0].joint_ffn.write.weight[slot*C.width:(slot+1)*C.width].add_(torch.randn(C.width, C.width)*.1)
            assert (attn(ids, return_logits=True).logits-ref).abs().max() > 1e-10
            assert (ffn(ids, return_logits=True).logits-ref).abs().max() > 1e-10


@pytest.mark.parametrize('chunk', [1, 2, 4])
def test_causal_repeat_cache_and_cache_history(chunk):
    model = MainReadoutJointFFNDecoder(C, 1001, RT).eval()
    x, _ = inputs()
    with torch.no_grad():
        full = model(x, return_logits=True, use_cache=True)
        assert torch.equal(full.logits, model(x, return_logits=True).logits)
        y = x.clone(); y[:, 4:] = (y[:, 4:]+3) % C.vocab
        assert torch.equal(full.logits[:, :4], model(y, return_logits=True).logits[:, :4])
        cache, pieces = None, []
        for start in range(0, 8, chunk):
            old = copy.deepcopy(cache)
            out = model(x[:, start:start+chunk], cache=cache, use_cache=True, return_logits=True)
            if old is not None:
                for a, b in zip(cache.layers, old.layers):
                    assert torch.equal(a.main.key, b.main.key) and torch.equal(a.main.value, b.main.value)
            pieces.append(out.logits); cache = out.cache
        torch.testing.assert_close(torch.cat(pieces, 1), full.logits, rtol=2e-10, atol=2e-10)
        for a, b in zip(cache.layers, full.cache.layers):
            torch.testing.assert_close(a.main.key, b.main.key, rtol=2e-10, atol=2e-10)
            torch.testing.assert_close(a.main.value, b.main.value, rtol=2e-10, atol=2e-10)
        with pytest.raises(ValueError): model(x[:, :1], cache=cache)


@pytest.mark.parametrize('micro', [1, 2])
def test_full_cpu_checkpoint_next_update_recovery_and_cross_readout_rejected(micro):
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    rt = replace(RT, micro_batch=micro)
    model = MainReadoutJointFFNDecoder(C, 1001, rt)
    optimizer = optimizer_for(model, cfg)
    class SyntheticCursor:
        def __init__(self): self.consumed = 0
        def state_dict(self): return {'consumed_batches': self.consumed, 'fixture': 'synthetic-no-dataset'}
        def restore(self, value): self.consumed = value['consumed_batches']
        def next(self):
            x = (torch.arange(16).reshape(2, 8)+self.consumed*7) % C.vocab
            self.consumed += 1
            return x, (x+1) % C.vocab
    stream = SyntheticCursor()
    identity = {'train': asdict(cfg), 'architecture': model.method_identity(), 'CPU_fixture_only': True}
    train_step(model, optimizer, *stream.next(), cfg, 0)
    state = checkpoint_state(model, optimizer, stream, 1, identity, .1)
    buffer = io.BytesIO(); torch.save(state, buffer)
    draws = (random.random(), np.random.random(), torch.rand(3))
    expected = train_step(model, optimizer, *stream.next(), cfg, 1)
    restored = MainReadoutJointFFNDecoder(C, 1001, rt)
    opt, cursor = optimizer_for(restored, cfg), SyntheticCursor()
    buffer.seek(0); saved = torch.load(buffer, weights_only=False)
    assert restore_training(saved, restored, opt, cursor, identity) == (1, .1)
    equal_tree(draws, (random.random(), np.random.random(), torch.rand(3)))
    assert expected == train_step(restored, opt, *cursor.next(), cfg, 1)
    equal_tree(model.state_dict(), restored.state_dict())
    equal_tree(optimizer.state_dict(), opt.state_dict())
    assert cursor.state_dict() == stream.state_dict()
    sum_identity = {**identity, 'architecture': JointFFNDecoder(C, 1001, rt).method_identity()}
    with pytest.raises(RuntimeError): restore_training(saved, restored, opt, cursor, sum_identity)


def test_checkpointed_head_loss_and_gradient_match():
    a = MainReadoutJointFFNDecoder(C, 1001, replace(RT, checkpoint_head=True, output_chunk=3))
    b = MainReadoutJointFFNDecoder(C, 1001, replace(RT, checkpoint_head=False, output_chunk=3))
    la, lb = a.loss(*inputs()).loss, b.loss(*inputs()).loss
    assert torch.equal(la, lb)
    la.backward(); lb.backward()
    for p, q in zip(a.parameters(), b.parameters()): assert torch.equal(p.grad, q.grad)


def test_unsupported_execution_rejected():
    with pytest.raises(ValueError): MainReadoutJointFFNDecoder(C, runtime=replace(RT, compiled=True))
    with pytest.raises(ValueError): MainReadoutJointFFNDecoder(C, runtime=replace(RT, prefetch=1))
    with pytest.raises(ValueError): MainReadoutJointFFNDecoder(C, runtime=replace(RT, head_precision='bf16'))
