"""New baseline semantics and identity; synthetic CPU inputs, no dataset bodies."""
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

from qstreams_attn_transfer.config import run_order as original_order
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_attn_transfer_r5.config import combined_order as previous_order
from qstreams_attn_transfer_r5.model import MatchedSingleDecoder
from qstreams_attn_transfer_r6.config import (
    FAMILY, MODE, TC1_PROTOCOL_SHA256, TARGETS_PER_RUN, additional_order,
    combined_order, parameter_count, reference_contrasts,
)
from qstreams_attn_transfer_r6.model import StandardSingleDecoder, build_model
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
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


def inputs(c=C):
    x = (torch.arange(2*c.context).reshape(2, c.context)*3+1) % c.vocab
    return x, (x+1) % c.vocab


def equal_tree(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor): assert torch.equal(a, b)
    elif isinstance(a, np.ndarray): assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal_tree(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal_tree(x, y)
    else: assert a == b


def rms_literal(x, norm):
    return x*torch.rsqrt(x.square().mean(-1, keepdim=True)+norm.eps)*norm.weight


def rope_literal(x, theta):
    angles = torch.outer(torch.arange(x.shape[-2], dtype=x.dtype),
                         theta**(-torch.arange(0, x.shape[-1], 2, dtype=x.dtype)/x.shape[-1]))
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a*angles.cos()-b*angles.sin(), a*angles.sin()+b*angles.cos()), -1).flatten(-2)


def literal_logits(m, ids):
    c = m.config
    h = F.embedding(ids, m.embedding.weight)
    batch, length = ids.shape
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    for layer in m.layers:
        normed = rms_literal(h, layer.attention_norm)
        q, k, v = [F.linear(normed, w).reshape(batch, length, c.heads, c.width//c.heads).transpose(1, 2)
                   for w in layer.qkv.weight.chunk(3, 0)]
        q, k = rope_literal(q, c.rope_theta), rope_literal(k, c.rope_theta)
        probabilities = (q@k.transpose(-1, -2)/math.sqrt(c.width//c.heads)).masked_fill(~mask, -torch.inf).softmax(-1)
        a = (probabilities@v).transpose(1, 2).reshape(batch, length, c.width)
        h = h+F.linear(a, layer.output.weight)
        ffn = layer.ffns['0']
        z = F.gelu(F.linear(rms_literal(h, layer.ffn_norm), ffn.up.weight), approximate='tanh')
        h = h+F.linear(z, ffn.down.weight)
    return F.linear(rms_literal(h, m.final_norm), m.embedding.weight)


def test_scope_exact141_prefix_and_only_three_standard_runs():
    rows = combined_order()
    assert rows[:141] == previous_order()
    assert rows[:99] == original_order()
    assert len(rows) == len({(r['seed'], r['family'], r['mode']) for r in rows}) == 144
    assert len({r['condition'] for r in rows}) == 48
    assert len({r['condition'] for r in rows[99:]}) == 15
    assert rows[141:] == additional_order()
    assert [r['seed'] for r in rows[141:]] == [1001, 2002, 3003]
    assert all((r['family'], r['mode']) == (FAMILY, MODE) for r in rows[141:])
    assert len(rows)*TARGETS_PER_RUN == 43_198_709_760
    assert len(rows[99:])*TARGETS_PER_RUN == 13_499_596_800


def test_protocol_inherits_tc1_and_preserves_all_scientific_limits():
    old_path = REPO/'protocol/qstreams-attn-transfer-tc1.json'
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == TC1_PROTOCOL_SHA256
    old = json.loads(old_path.read_text('utf-8'))
    new = json.loads((REPO/'protocol/qstreams-attn-transfer-r6.json').read_text('utf-8'))
    assert new['run_order'] == combined_order()
    assert new['implementation_overrides'] == old['implementation_overrides']
    assert new['qualification_and_stops']['numeric'] == old['qualification_and_stops']['numeric']
    assert new['statistics']['previous_statistics_preserved'] == old['statistics']
    for k, v in old['shared_recipe'].items():
        if k not in ('kind', 'ffn'): assert new['shared_recipe'][k] == v
    assert new['budget']['anchor'] == old['budget']['anchor']
    assert new['budget']['new_numeric_gpu_cap_hours'] is None
    assert new['scope']['pending_supplement_runs'] == 45
    assert new['scope']['total_conditions'] == 48
    assert new['qualification_and_stops']['new_candidates'][:-1] == old['qualification_and_stops']['new_candidates']
    assert new['architectures'][FAMILY+'_'+MODE]['production_training_ready'] is False


def test_reference_contrasts_sign_and_existing_families_not_pooled():
    contrasts = reference_contrasts()
    assert len(contrasts) == 11
    values = {r['condition']: .1+i for i, r in enumerate(combined_order())}
    for weights in contrasts.values():
        assert len(weights) == 2 and sum(weights.values()) == 0
        assert weights[FAMILY+'_'+MODE] == -1
        treatment = next(k for k, v in weights.items() if v == 1)
        assert treatment in values
        assert sum(values[k]*v for k, v in weights.items()) == values[treatment]-values[FAMILY+'_'+MODE]


def test_actual_meta_parameters_all_layers_and_single_stream_topology():
    c = ModelConfig(layers=16)
    with torch.device('meta'):
        m = build_model(c)
        other = MatchedSingleDecoder(c)
    assert sum(p.numel() for p in m.parameters()) == parameter_count(c) == 20_783_360
    assert sum(p.numel() for p in other.parameters()) == 23_929_088
    assert m.method_identity()['streams'] == 1
    assert m.method_identity()['gradient_contract']['required_matrix_blocks'] == 96
    assert m.spec.family == 'single' and m.variant == 'B'
    assert not any('lora' in n or 'side_output' in n or 'controller' in n for n, _ in m.named_parameters())
    for layer in m.layers:
        assert layer.ffns['0'].up.weight.shape == (1024, 256)
        assert layer.ffns['0'].down.weight.shape == (256, 1024)
        assert len(layer.side_outputs) == len(layer.controllers) == 0


@pytest.mark.parametrize('seed', [1001, 2002, 3003])
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_exact_core_B_initial_state_function_gradients_and_global_rng(seed, precision):
    rt = replace(RT, precision=precision)
    expected_rng = rng_state()
    m = build_model(C, seed=seed, runtime=rt)
    equal_tree(expected_rng, rng_state())
    old = Decoder(C, 'B', seed, rt)
    equal_tree(m.state_dict(), old.state_dict())
    ids, targets = inputs()
    assert torch.equal(m(ids, return_logits=True).logits, old(ids, return_logits=True).logits)
    loss, reference = m.loss(ids, targets).loss, old.loss(ids, targets).loss
    assert torch.equal(loss, reference)
    loss.backward(); reference.backward()
    for p, q in zip(m.parameters(), old.parameters()): assert torch.equal(p.grad, q.grad)


@pytest.mark.parametrize('seed', [1001, 2002, 3003])
def test_shared_weights_are_paired_with_hosts_and_matched_single(seed):
    m = build_model(C, seed=seed, runtime=RT)
    for host in ('HC', 'MHC', 'GR'):
        host_model = TransferDecoder(C, host, 'base', seed=seed, runtime=RT)
        assert torch.equal(m.embedding.weight, host_model.embedding.weight)
        assert torch.equal(m.final_norm.weight, host_model.final_norm.weight)
        for a, b in zip(m.layers, host_model.layers):
            assert torch.equal(a.qkv.weight, b.qkv.weight)
            assert torch.equal(a.output.weight, b.output.weight)
            assert torch.equal(a.ffns['0'].up.weight, b.ffns['0'].up.weight)
            assert torch.equal(a.ffns['0'].down.weight, b.ffns['0'].down.weight)
    matched = MatchedSingleDecoder(C, seed, RT)
    for a, b in zip(m.layers, matched.layers):
        assert torch.equal(a.qkv.weight, b.qkv.weight)
        assert torch.equal(a.output.weight, b.output.weight)
        # Width and FFN initialization intentionally differ from the matched baseline.
        assert a.ffns['0'].up.out_features == 4*C.width
        assert b.ffns['0'].up.out_features == 11*C.width//2


@pytest.mark.parametrize('perturbed', [False, True])
def test_independent_dense_formula_all_parameter_gradients_and_AdamW(perturbed):
    a = build_model(C, seed=1001, runtime=RT)
    if perturbed:
        with torch.no_grad():
            for p in a.parameters(): p.add_(torch.randn_like(p)*.025)
    b = copy.deepcopy(a)
    ids, targets = inputs()
    la, lb = a(ids, return_logits=True).logits, literal_logits(b, ids)
    torch.testing.assert_close(la, lb, rtol=2e-11, atol=2e-11)
    F.cross_entropy(la.flatten(0, 1), targets.flatten()).backward()
    F.cross_entropy(lb.flatten(0, 1), targets.flatten()).backward()
    oa, ob = optimizer_for(a, TrainConfig(lr=.001)), optimizer_for(b, TrainConfig(lr=.001))
    for p, q in zip(a.parameters(), b.parameters()):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad, q.grad, rtol=2e-10, atol=2e-12)
    oa.step(); ob.step()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_sixteen_layers_all_matrix_blocks_and_hidden_units_open(precision):
    c = replace(C, layers=16)
    m = build_model(c, seed=1001, runtime=replace(RT, precision=precision))
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = optimizer_for(m, TrainConfig(lr=.001))
    m.loss(*inputs(c)).loss.backward()
    for layer in m.layers:
        for grad in (*layer.qkv.weight.grad.chunk(3, 0), layer.output.weight.grad,
                     layer.ffns['0'].up.weight.grad, layer.ffns['0'].down.weight.grad):
            assert bool(torch.isfinite(grad).all()) and grad.norm() > 0
        assert bool((layer.ffns['0'].up.weight.grad.norm(dim=1) > 0).all())
        assert bool((layer.ffns['0'].down.weight.grad.norm(dim=0) > 0).all())
    for p in m.parameters(): assert p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.norm() > 0
    opt.step()
    for n, p in m.named_parameters(): assert not torch.equal(p.detach(), before[n])


@pytest.mark.parametrize('chunk', [1, 4])
@pytest.mark.parametrize('perturbed', [False, True])
def test_cache_history_causality_repeat_and_context_limits(chunk, perturbed):
    m = build_model(C, seed=1001, runtime=RT).eval()
    x, _ = inputs()
    with torch.no_grad():
        if perturbed:
            for p in m.parameters(): p.add_(torch.randn_like(p)*.02)
        full = m(x, use_cache=True, return_logits=True)
        assert torch.equal(full.logits, m(x, return_logits=True).logits)
        altered = x.clone(); altered[:, 4:] = (altered[:, 4:]+7) % C.vocab
        assert torch.equal(full.logits[:, :4], m(altered, return_logits=True).logits[:, :4])
        cache, pieces = None, []
        for start in range(0, C.context, chunk):
            old = copy.deepcopy(cache)
            out = m(x[:, start:start+chunk], cache=cache, use_cache=True, return_logits=True)
            if old is not None:
                for a, b in zip(cache.layers, old.layers):
                    assert torch.equal(a.main.key, b.main.key) and torch.equal(a.main.value, b.main.value)
            cache = out.cache; pieces.append(out.logits)
        torch.testing.assert_close(torch.cat(pieces, 1), full.logits, rtol=2e-10, atol=2e-10)
        for a, b in zip(cache.layers, full.cache.layers):
            torch.testing.assert_close(a.main.key, b.main.key, rtol=2e-10, atol=2e-10)
            torch.testing.assert_close(a.main.value, b.main.value, rtol=2e-10, atol=2e-10)
        with pytest.raises(ValueError): m(x[:, :1], cache=cache)


@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
@pytest.mark.parametrize('micro', [1, 2])
def test_full_next_update_recovery_rejects_legacy_and_other_identity(precision, micro):
    rt = replace(RT, precision=precision, micro_batch=micro)
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    class SyntheticCursor:
        def __init__(self): self.consumed = 0
        def state_dict(self): return {'consumed_batches': self.consumed, 'fixture': 'synthetic-no-dataset'}
        def restore(self, value): self.consumed = value['consumed_batches']
        def next(self):
            x = (inputs()[0]+self.consumed*7) % C.vocab
            self.consumed += 1
            return x, (x+1) % C.vocab
    m, cursor = build_model(C, seed=1001, runtime=rt), SyntheticCursor()
    opt = optimizer_for(m, cfg)
    identity = {'train': asdict(cfg), 'model': asdict(C), 'runtime': asdict(rt),
                'architecture': m.method_identity(), 'CPU_fixture_only': True}
    train_step(m, opt, *cursor.next(), cfg, 0)
    state = checkpoint_state(m, opt, cursor, 1, identity, .1)
    stream = io.BytesIO(); torch.save(state, stream)
    draws = (random.random(), np.random.random(), torch.rand(3))
    expected = train_step(m, opt, *cursor.next(), cfg, 1)
    restored, new_cursor = build_model(C, seed=1001, runtime=rt), SyntheticCursor()
    new_opt = optimizer_for(restored, cfg)
    stream.seek(0); saved = torch.load(stream, weights_only=False)
    assert restore_training(saved, restored, new_opt, new_cursor, identity) == (1, .1)
    equal_tree(draws, (random.random(), np.random.random(), torch.rand(3)))
    assert train_step(restored, new_opt, *new_cursor.next(), cfg, 1) == expected
    equal_tree(m.state_dict(), restored.state_dict())
    equal_tree(opt.state_dict(), new_opt.state_dict())
    assert cursor.state_dict() == new_cursor.state_dict()
    for wrong in ({**identity, 'architecture': {'family': 'B', 'legacy_S7': True}},
                  {**identity, 'architecture': MatchedSingleDecoder(C, 1001, rt).method_identity()},
                  {**identity, 'runtime': {**identity['runtime'], 'compiled': True}}):
        with pytest.raises(RuntimeError): restore_training(saved, restored, new_opt, new_cursor, wrong)
    unsafe = copy.deepcopy(saved); unsafe['scheduler']['completed_steps'] = 0
    with pytest.raises(RuntimeError): restore_training(unsafe, restored, new_opt, new_cursor, identity)


@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_checkpointed_head_loss_and_gradients(precision):
    a = build_model(C, seed=1001, runtime=replace(RT, precision=precision, checkpoint_head=True, output_chunk=3))
    b = build_model(C, seed=1001, runtime=replace(RT, precision=precision, output_chunk=3))
    la, lb = a.loss(*inputs()).loss, b.loss(*inputs()).loss
    assert torch.equal(la, lb)
    la.backward(); lb.backward()
    for p, q in zip(a.parameters(), b.parameters()): assert torch.equal(p.grad, q.grad)


def test_unsupported_condition_or_execution_rejected_before_construction():
    for family, mode in (('B', 'baseline'), (FAMILY, 'ffn_5p5d'), ('SINGLE_MATCHED', MODE)):
        with pytest.raises(ValueError): build_model(C, family, mode)
    for kwargs in ({'compiled': True}, {'prefetch': 1}, {'head_precision': 'bf16'}):
        with pytest.raises(ValueError): StandardSingleDecoder(C, runtime=replace(RT, **kwargs))
