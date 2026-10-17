"""Retained-function/gradient/cache equivalence and TC1 identity boundaries."""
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

from qstreams_attn_transfer_r4.model import MainReadoutJointFFNDecoder
from qstreams_attn_transfer_r5.model import IndependentFFNDecoder
from qstreams_attn_transfer_tc1.config import (
    AFFECTED_CONDITIONS, R5_PROTOCOL_SHA256, VERSION, parameter_count, removed_slices,
)
from qstreams_attn_transfer_tc1.model import MainOnlyFFN, build_model
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import (
    checkpoint_state, configure_numerics, optimizer_for, restore_training, rng_state, train_step,
)

REPO = Path(__file__).resolve().parents[2]
C = ModelConfig.tiny()
RT = RuntimeConfig(precision='fp64', checkpoint_head=False)


@pytest.fixture(autouse=True)
def cpu_only_deterministic(): configure_numerics(37, 'cpu')


def old_model(config, family, seed=1001, runtime=RT):
    if family == 'JOINT_FFN': return MainReadoutJointFFNDecoder(config, seed, runtime)
    return IndependentFFNDecoder(config, seed, runtime, readout='main')


def retained(tensor, name, config, family):
    prefix, d = f'layers.{config.layers-1}', config.width
    if name == prefix+'.joint_ffn.write.weight': return tensor[:d]
    if family == 'INDEPENDENT_FFN' and name == prefix+'.joint_ffn.read.weight': return tensor[:, :d]
    return tensor


def equal_tree(a, b):
    if isinstance(a, torch.Tensor): assert torch.equal(a, b)
    elif isinstance(a, np.ndarray): assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal_tree(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b): equal_tree(x, y)
    else: assert a == b


def inputs(c=C, batch=8):
    ids = (torch.arange(batch*c.context).reshape(batch, c.context)*7+3) % c.vocab
    return ids, (ids+1) % c.vocab


def compare_outputs(left, right, target, precision):
    if precision == 'fp64':
        torch.testing.assert_close(left, right, rtol=2e-10, atol=2e-11)
    else:
        rel = (left.double()-right.double()).norm()/right.double().norm().clamp_min(1e-30)
        assert float(rel) <= .01
        ces = [F.cross_entropy(x.flatten(0, 1), target.flatten(), reduction='none').reshape_as(target)
               .double().mean(-1) for x in (left, right)]
        diff = ces[0]-ces[1]
        assert float(diff.mean().abs()) <= .0005 and float(diff.abs().mean()) <= .0005


def compare_gradients(new, old, family, precision):
    old_params = dict(old.named_parameters())
    error_sq = reference_sq = 0.
    for name, p in new.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all())
        ref = retained(old_params[name].grad, name, new.config, family)
        if precision == 'fp64':
            torch.testing.assert_close(p.grad, ref, rtol=2e-9, atol=2e-11)
        diff = (p.grad.double()-ref.double()).norm()
        norm = ref.double().norm()
        assert float(diff) <= .12*float(norm)+2e-6*math.sqrt(ref.numel())
        error_sq += float(diff)**2; reference_sq += float(norm)**2
    assert math.sqrt(error_sq/max(reference_sq, 1e-30)) <= .025


def block_gradients(m):
    d = m.config.width
    for i, layer in enumerate(m.layers):
        for j, g in enumerate(layer.qkv.weight.grad.split(d, 0)): yield i, 'qkv', j, g
        for j, out in enumerate((layer.output, *layer.side_outputs)):
            yield i, 'attention_output', j, out.weight.grad
        for kind, axis in [('read', 1), ('write', 0)]:
            for j, g in enumerate(getattr(layer.joint_ffn, kind).weight.grad.split(d, axis)):
                yield i, 'ffn_'+kind, j, g


def test_protocol_preserves141_order_recipe_limits_and_contrasts():
    path = REPO/'protocol/qstreams-attn-transfer-r5.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == R5_PROTOCOL_SHA256
    old = json.loads(path.read_text('utf-8'))
    new = json.loads((REPO/'protocol/qstreams-attn-transfer-tc1.json').read_text('utf-8'))
    for k in ('run_order', 'additional_order', 'scope', 'seeds', 'budget', 'delivery'):
        assert new[k] == old[k]
    assert len(new['run_order']) == 141 and new['amendment']['added_runs'] == 0
    assert new['amendment']['affected_runs'] == 6
    assert new['statistics']['new_contrasts'] == old['statistics']['new_contrasts']
    assert new['statistics']['previous_statistics_preserved'] == old['statistics']['previous_statistics_preserved']
    for k, v in old['shared_recipe'].items():
        if k != 'ffn': assert new['shared_recipe'][k] == v
    for k, v in old['qualification_and_stops'].items():
        if k != 'checks': assert new['qualification_and_stops'][k] == v
    assert new['authorization']['new_numeric_gpu_cap_hours'] is None
    assert set(new['implementation_overrides']) == {f+'_'+m for f, m in AFFECTED_CONDITIONS}
    for k in ('INDEPENDENT_FFN_qkv_o_independent', 'SINGLE_MATCHED_ffn_5p5d'):
        assert new['architectures'][k] == old['architectures'][k]


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
@pytest.mark.parametrize('layers,width,vocab', [(1, 8, 23), (3, 16, 41), (16, 256, 32000)])
def test_physical_inventory_and_actual_last_shapes(family, mode, layers, width, vocab):
    c = replace(C, layers=layers, width=width, vocab=vocab)
    with torch.device('meta'):
        m = build_model(c, family, mode)
        old = old_model(c, family)
    actual = sum(p.numel() for p in m.parameters())
    multiplier = 3 if family == 'JOINT_FFN' else 9
    assert actual == parameter_count(c, family, mode) == sum(p.numel() for p in old.parameters())-multiplier*width**2
    last = m.layers[-1]
    assert last.joint_ffn.write.weight.shape == (width, width)
    assert last.joint_ffn.read.weight.shape == (width, (4 if family == 'JOINT_FFN' else 1)*width)
    assert len(last.side_outputs) == (3 if family == 'JOINT_FFN' else 0)
    for layer in m.layers[:-1]:
        assert len(layer.side_outputs) == 3
        assert layer.joint_ffn.read.weight.shape == (width, 4*width)
        assert layer.joint_ffn.write.weight.shape == (4*width, width)
    ident = m.method_identity()
    assert ident['gradient_contract']['expected_zero_task_gradient_slices'] == []
    assert ident['gradient_contract']['stored_parameters'] == actual
    assert not ident['production_training_ready'] and ident['version'] == VERSION
    assert 'readout_gradient_contract' not in ident
    assert sum(r['parameters'] for r in removed_slices(c, family, mode)) == multiplier*width**2


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
@pytest.mark.parametrize('seed', [1001, 2002, 3003])
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_initialization_is_exact_old_slices_and_rng_untouched(family, mode, seed, precision):
    rt = replace(RT, precision=precision)
    old = old_model(C, family, seed, rt)
    before = rng_state()
    m = build_model(C, family, mode, seed, rt)
    equal_tree(before, rng_state())
    refs = old.state_dict()
    for name, tensor in m.state_dict().items():
        assert torch.equal(tensor, retained(refs[name], name, C, family))
        assert tensor.is_contiguous()
    missing = refs.keys()-m.state_dict().keys()
    assert missing == ({f'layers.2.side_outputs.{j}.weight' for j in range(3)} if family == 'INDEPENDENT_FFN' else set())
    opt = optimizer_for(m, TrainConfig())
    optimizer_ids = {id(p) for group in opt.param_groups for p in group['params']}
    assert optimizer_ids == {id(p) for p in m.parameters()}


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
@pytest.mark.parametrize('layers', [1, 3])
def test_logits_loss_and_every_retained_gradient_vs_uncropped(family, mode, precision, layers):
    c, rt = replace(C, layers=layers), replace(RT, precision=precision)
    old, new = old_model(c, family, runtime=rt), build_model(c, family, mode, 1001, rt)
    # Nonzero arbitrary old dead parameters and perturbed live parameters avoid
    # relying on the copied attention initialization or tiny FFN outputs alone.
    with torch.no_grad():
        for name, p in old.named_parameters():
            if p.ndim > 1: p.add_(torch.randn_like(p)*.015)
        for name, p in new.named_parameters(): p.copy_(retained(dict(old.named_parameters())[name], name, c, family))
    x, y = inputs(c)
    compare_outputs(new(x, return_logits=True).logits, old(x, return_logits=True).logits, y, precision)
    la, lb = new.loss(x, y).loss, old.loss(x, y).loss
    assert float((la-lb).abs()) <= (1e-12 if precision == 'fp64' else .0005)
    la.backward(); lb.backward()
    compare_gradients(new, old, family, precision)
    for row in removed_slices(c, family, mode):
        g = dict(old.named_parameters())[row['parameter']].grad
        if row['axis'] is not None: g = g.narrow(row['axis'], row['start'], row['stop']-row['start'])
        assert torch.count_nonzero(g) == 0


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
def test_multiple_fp64_adamw_updates_match_retained_reference(family, mode):
    old, new = old_model(C, family), build_model(C, family, mode, 1001, RT)
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    a, b = optimizer_for(old, cfg), optimizer_for(new, cfg)
    for step in range(4):
        x, y = inputs(batch=2)
        x, y = (x+step*5) % C.vocab, (y+step*5) % C.vocab
        ra, rb = train_step(old, a, x, y, cfg, step), train_step(new, b, x, y, cfg, step)
        for key in ra: assert math.isclose(ra[key], rb[key], rel_tol=2e-10, abs_tol=2e-11)
        refs = dict(old.named_parameters())
        for name, p in new.named_parameters():
            q = refs[name]
            torch.testing.assert_close(p, retained(q, name, C, family), rtol=2e-9, atol=2e-11)
            for key in ('exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(b.state[p][key], retained(a.state[q][key], name, C, family), rtol=2e-9, atol=2e-11)


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
@pytest.mark.parametrize('chunk', [1, 4])
def test_causal_repeat_and_cached_equivalence_without_history_mutation(family, mode, precision, chunk):
    rt = replace(RT, precision=precision)
    a, b = build_model(C, family, mode, 1001, rt).eval(), old_model(C, family, runtime=rt).eval()
    x, y = inputs(batch=2)
    with torch.no_grad():
        full = a(x, return_logits=True, use_cache=True)
        assert torch.equal(full.logits, a(x, return_logits=True).logits)
        future = x.clone(); future[:, 4:] = (future[:, 4:]+3) % C.vocab
        assert torch.equal(full.logits[:, :4], a(future, return_logits=True).logits[:, :4])
        ca = cb = None
        pieces = []
        for start in range(0, C.context, chunk):
            prior = copy.deepcopy(ca)
            oa = a(x[:, start:start+chunk], cache=ca, use_cache=True, return_logits=True)
            ob = b(x[:, start:start+chunk], cache=cb, use_cache=True, return_logits=True)
            compare_outputs(oa.logits, ob.logits, y[:, start:start+chunk], precision)
            if prior is not None:
                for u, v in zip(ca.layers, prior.layers):
                    assert torch.equal(u.main.key, v.main.key) and torch.equal(u.main.value, v.main.value)
            ca, cb = oa.cache, ob.cache
            for u, v in zip(ca.layers, cb.layers):
                assert torch.equal(u.main.key, v.main.key) and torch.equal(u.main.value, v.main.value)
            pieces.append(oa.logits)
        compare_outputs(torch.cat(pieces, 1), full.logits, y, precision)
        with pytest.raises(ValueError): a(x[:, :1], cache=ca)


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
@pytest.mark.parametrize('micro', [1, 2])
def test_full_restore_and_reject_old_or_other_implementation(family, mode, micro):
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    rt = replace(RT, micro_batch=micro)
    m = build_model(C, family, mode, 1001, rt)
    opt = optimizer_for(m, cfg)
    class Cursor:
        def __init__(self): self.n = 0
        def state_dict(self): return {'consumed_batches': self.n, 'synthetic_only': True}
        def restore(self, value): self.n = value['consumed_batches']
        def next(self):
            x, y = inputs(batch=2); self.n += 1
            return (x+self.n*3) % C.vocab, (y+self.n*3) % C.vocab
    cursor = Cursor()
    ident = {'train': asdict(cfg), 'architecture': m.method_identity(), 'synthetic_CPU_only': True}
    train_step(m, opt, *cursor.next(), cfg, 0)
    state = checkpoint_state(m, opt, cursor, 1, ident, .1)
    data = io.BytesIO(); torch.save(state, data)
    draws = (random.random(), np.random.random(), torch.rand(5))
    expected = train_step(m, opt, *cursor.next(), cfg, 1)
    restored, cur = build_model(C, family, mode, 1001, rt), Cursor()
    opt2 = optimizer_for(restored, cfg)
    data.seek(0); saved = torch.load(data, weights_only=False)
    assert restore_training(saved, restored, opt2, cur, ident) == (1, .1)
    equal_tree(draws, (random.random(), np.random.random(), torch.rand(5)))
    assert expected == train_step(restored, opt2, *cur.next(), cfg, 1)
    equal_tree(m.state_dict(), restored.state_dict()); equal_tree(opt.state_dict(), opt2.state_dict())
    assert cursor.state_dict() == cur.state_dict()
    wrong = {**ident, 'architecture': old_model(C, family, runtime=rt).method_identity()}
    before = copy.deepcopy(restored.state_dict())
    with pytest.raises(RuntimeError): restore_training(saved, restored, opt2, cur, wrong)
    equal_tree(before, restored.state_dict())
    other = next(pair for pair in AFFECTED_CONDITIONS if pair != (family, mode))
    wrong = {**ident, 'architecture': build_model(C, *other, 1001, rt).method_identity()}
    with pytest.raises(RuntimeError): restore_training(saved, restored, opt2, cur, wrong)


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
def test_trace_slot_truth_and_removed_computation_not_invoked(family, mode):
    m, old = build_model(C, family, mode, 1001, RT), old_model(C, family)
    calls = []
    def hook(name): return lambda module, args, output: calls.append((name, tuple(output.shape)))
    handles = [module.register_forward_hook(hook(name)) for name, module in m.named_modules()
               if isinstance(module, torch.nn.Linear)]
    out, ref = m(inputs()[0], trace=True), old(inputs()[0], trace=True)
    for handle in handles: handle.remove()
    for a, b in zip(out.traces[:-1], ref.traces[:-1]):
        for key, value in b.items():
            if isinstance(value, torch.Tensor): assert torch.equal(a[key], value)
    t = out.traces[-1]
    assert t['streams_after_slots'] == t['ffn_output_slots'] == [0]
    assert t['streams_after'].shape[-2] == t['ffn_outputs'].shape[-2] == 1
    n = 4 if family == 'JOINT_FFN' else 1
    assert t['attention_output_slots'] == t['streams_after_attention_slots'] == list(range(n))
    assert t['attention_updates'].shape[-2] == t['streams_after_attention'].shape[-2] == n
    assert t['terminal_pruned'] and t['streams_before'].shape[-2] == 4
    prefix = f'layers.{C.layers-1}'
    assert len([name for name, shape in calls if name == prefix+'.joint_ffn.write']) == 1
    assert [shape[-1] for name, shape in calls if name == prefix+'.joint_ffn.write'] == [C.width]
    side_calls = [name for name, shape in calls if name.startswith(prefix+'.side_outputs.')]
    assert len(side_calls) == (3 if family == 'JOINT_FFN' else 0)


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
def test_last_ffn_literal_formula_and_all_retained_input_dependencies(family, mode):
    m = build_model(C, family, mode, 1001, RT)
    f = m.layers[-1].joint_ffn
    assert isinstance(f, MainOnlyFFN)
    x = torch.randn(2, 3, f.input_streams, C.width, dtype=torch.float64, requires_grad=True)
    expected = F.gelu(x.flatten(-2) @ f.read.weight.T, approximate='tanh') @ f.write.weight.T
    assert torch.equal(f(x), expected)
    gx, gr, gw = torch.autograd.grad(expected.square().sum(), (x, f.read.weight, f.write.weight))
    assert all(gx[..., j, :].norm() > 0 for j in range(f.input_streams))
    assert gr.norm() > 0 and gw.norm() > 0
    with pytest.raises(ValueError): f(torch.zeros(2, 3, C.width, dtype=torch.float64))


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
def test_checkpointed_head_same_gradients(family, mode):
    a = build_model(C, family, mode, 1001, replace(RT, checkpoint_head=True, output_chunk=3))
    b = build_model(C, family, mode, 1001, replace(RT, checkpoint_head=False, output_chunk=3))
    la, lb = a.loss(*inputs(batch=2)).loss, b.loss(*inputs(batch=2)).loss
    assert torch.equal(la, lb)
    la.backward(); lb.backward()
    for p, q in zip(a.parameters(), b.parameters()): assert torch.equal(p.grad, q.grad)


@pytest.mark.parametrize('family,mode', AFFECTED_CONDITIONS)
def test_full_depth_all_retained_blocks_have_task_gradients(family, mode):
    c = replace(C, layers=16)
    m = build_model(c, family, mode, 1001, RT)
    m.loss(*inputs(c, batch=2)).loss.backward()
    blocks = list(block_gradients(m))
    assert len(blocks) == (237 if family == 'JOINT_FFN' else 231)
    assert all(g is not None and bool(torch.isfinite(g).all()) and g.norm() > 0 for _, _, _, g in blocks)
    assert len([g for i, kind, j, g in blocks if kind == 'qkv']) == 48


def test_nonaffected_conditions_and_unsupported_execution_rejected():
    for family, mode in [('JOINT_FFN', 'qkv_o_bottleneck'), ('INDEPENDENT_FFN', 'qkv_o_independent'), ('SINGLE_MATCHED', 'ffn_5p5d')]:
        with pytest.raises(ValueError): build_model(C, family, mode)
    for f, m in AFFECTED_CONDITIONS:
        for kwargs in ({'compiled': True}, {'prefetch': 1}, {'head_precision': 'bf16'}):
            with pytest.raises(ValueError): build_model(C, f, m, runtime=replace(RT, **kwargs))
