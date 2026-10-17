"""Independent formulas, live blocks, causal/cache behavior and CPU recovery."""
from dataclasses import asdict, replace
import copy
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

from qstreams_attn_transfer_r2.config import combined_order as old_order
from qstreams_attn_transfer_r3.config import (CONDITION, R2_PROTOCOL_SHA256, additional_order,
    combined_order, parameter_count, planned_comparisons)
from qstreams_attn_transfer_r3.model import JointFFN, JointFFNDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig, namespace_seed
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import (checkpoint_state, configure_numerics, optimizer_for,
    restore_training, rng_state, train_step)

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


def perturb_outputs(model):
    with torch.no_grad():
        for layer in model.layers:
            for j, side in enumerate(layer.side_outputs):
                side.weight.add_(torch.randn_like(side.weight) * (.01*(j+1)))


def literal_rms(x, norm):
    return x / (x.square().mean(-1, keepdim=True)+norm.eps).sqrt()*norm.weight


def literal_rope(x, theta):
    t, d = x.shape[-2:]
    angle = torch.arange(t, dtype=x.dtype)[:, None] * theta**(-torch.arange(0, d, 2, dtype=x.dtype)/d)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()), -1).flatten(-2)


def literal_network(model, ids):
    d = model.config.width
    h = [F.embedding(ids, model.embedding.weight)]*4
    for layer in model.layers:
        q, k, v = [F.linear(literal_rms(h[j+1], layer.attention_norm),
                           layer.qkv.weight[j*d:(j+1)*d])
                   .reshape(*ids.shape, model.config.heads, d//model.config.heads).transpose(1, 2)
                   for j in range(3)]
        q, k = literal_rope(q, model.config.rope_theta), literal_rope(k, model.config.rope_theta)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d//model.config.heads)
        mask = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool).tril()
        a = (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v).transpose(1, 2).flatten(-2)
        after = [h[i] + F.linear(a, out.weight) for i, out in enumerate((layer.output, *layer.side_outputs))]
        # Read as four separate dense blocks, then write four separate blocks.
        read = sum(F.linear(literal_rms(after[j], layer.ffn_norm),
                            layer.joint_ffn.read.weight[:, j*d:(j+1)*d]) for j in range(4))
        z = F.gelu(read, approximate='tanh')
        h = [after[i]+F.linear(z, layer.joint_ffn.write.weight[i*d:(i+1)*d]) for i in range(4)]
    return literal_rms(sum(h), model.final_norm)


def test_protocol_order_and_previous_scope_unchanged():
    old_path = REPO/'protocol/qstreams-attn-transfer-r2.json'
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == R2_PROTOCOL_SHA256
    old = json.loads(old_path.read_text('utf-8'))
    p = json.loads((REPO/'protocol/qstreams-attn-transfer-r3.json').read_text('utf-8'))
    assert combined_order()[:126] == old['run_order'] == old_order()
    assert p['run_order'] == combined_order() and p['additional_order'] == additional_order()
    assert len(combined_order()) == 129
    assert len({(r['seed'], r['condition']) for r in combined_order()}) == 129
    assert len({r['condition'] for r in combined_order()}) == 43
    assert [r['seed'] for r in additional_order()] == [1001, 2002, 3003]
    assert all(r['condition'] == CONDITION for r in additional_order())
    for key, value in old['shared_recipe'].items():
        if key not in ('kind', 'ffn', 'precision'):
            assert p['shared_recipe'][key] == value
    assert p['qualification_and_stops']['numeric'] == old['qualification_and_stops']['numeric']
    assert p['scope']['total_targets'] == 129*299991040
    assert p['scope']['pending_targets'] == 30*299991040
    assert p['budget']['new_quote'] is None and p['authorization']['new_numeric_gpu_cap_hours'] is None
    assert p['statistics']['new_comparisons'] == planned_comparisons()
    assert len(planned_comparisons()) == 6


@pytest.mark.parametrize('layers,width,vocab', [(1, 8, 23), (3, 16, 41), (16, 256, 32000)])
def test_parameter_inventory_and_no_controllers(layers, width, vocab):
    c = replace(C, layers=layers, width=width, vocab=vocab)
    with torch.device('meta'):
        model = JointFFNDecoder(c, runtime=RT)
    assert sum(p.numel() for p in model.parameters()) == parameter_count(c)
    assert parameter_count(c) == c.parameters('B')+3*layers*width**2
    assert not any('controller' in n or 'lora' in n or 'bias' in n for n, _ in model.named_parameters())
    for layer in model.layers:
        assert sum(p.numel() for p in layer.joint_ffn.parameters()) == 8*width**2
        assert layer.joint_ffn.read.weight.shape == (width, 4*width)
        assert layer.joint_ffn.write.weight.shape == (4*width, width)
    if width == 256:
        assert parameter_count(c) == 23929088


@pytest.mark.parametrize('seed', [1001, 2002, 3003])
def test_initialization_pairing_private_rng_and_fanin_rule(seed):
    before = rng_state()
    model = JointFFNDecoder(C, seed, RT)
    equal_tree(before, rng_state())
    vanilla = Decoder(C, 'B', seed, RT)
    assert torch.equal(model.embedding.weight, vanilla.embedding.weight)
    assert torch.equal(model.final_norm.weight, vanilla.final_norm.weight)
    for i, (a, b) in enumerate(zip(model.layers, vanilla.layers)):
        assert torch.equal(a.qkv.weight, b.qkv.weight)
        assert torch.equal(a.output.weight, b.output.weight)
        assert len({p.data_ptr() for p in [a.output.weight, *(s.weight for s in a.side_outputs)]}) == 4
        for side in a.side_outputs:
            assert torch.equal(side.weight, a.output.weight)
        for name, scale in [('read', .5), ('write', 2/math.sqrt(2*C.layers))]:
            p = getattr(a.joint_ffn, name).weight
            g = torch.Generator().manual_seed(namespace_seed(seed, f'layers.{i}.joint_ffn.{name}'))
            # Mirror FP32 initialization arithmetic order, before conversion to FP64.
            expected = torch.randn(p.shape, generator=g)*C.init_std
            expected = expected/2 if name == 'read' else expected/math.sqrt(2*C.layers)*2
            assert torch.equal(p, expected.double())
    identity = model.method_identity()
    assert identity['controllers'] == [] and identity['lora'] is False
    assert identity['qkv_slots'] == [1, 2, 3]
    assert identity['production_training_ready'] is False


def test_joint_ffn_dense_block_formula_and_all_gradients():
    m = JointFFN(8).double()
    x = torch.randn(2, 3, 4, 8, dtype=torch.float64, requires_grad=True)
    actual = m(x)
    z = F.gelu(sum(F.linear(x[..., j, :], m.read.weight[:, j*8:(j+1)*8]) for j in range(4)), approximate='tanh')
    expected = torch.stack([F.linear(z, m.write.weight[i*8:(i+1)*8]) for i in range(4)], -2)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    weight = torch.randn_like(actual)
    ga = torch.autograd.grad((actual*weight).sum(), (x, *m.parameters()), retain_graph=True)
    gb = torch.autograd.grad((expected*weight).sum(), (x, *m.parameters()))
    for a, b in zip(ga, gb): torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError): m(torch.zeros(2, 3, 8, dtype=torch.float64))


def test_literal_whole_network_and_all_parameter_gradients():
    model = JointFFNDecoder(C, 1001, RT)
    perturb_outputs(model)
    ids = torch.arange(16).reshape(2, 8) % C.vocab
    actual = model(ids).hidden
    expected = literal_network(model, ids)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    weight = torch.randn_like(actual)
    a = torch.autograd.grad((actual*weight).sum(), tuple(model.parameters()), retain_graph=True)
    b = torch.autograd.grad((expected*weight).sum(), tuple(model.parameters()))
    for x, y in zip(a, b): torch.testing.assert_close(x, y, rtol=2e-9, atol=2e-9)


def test_per_stream_norm_snapshot_single_ffn_and_final_sum():
    model = JointFFNDecoder(C, 1001, RT)
    perturb_outputs(model)
    calls = {}
    handles = []
    for i, layer in enumerate(model.layers):
        def capture(_module, args, _output, index=i):
            calls.setdefault(index, []).append(args[0].clone())
        handles.append(layer.joint_ffn.register_forward_hook(capture))
    result = model(torch.arange(8).reshape(1, 8), trace=True)
    for i, t in enumerate(result.traces):
        assert len(calls[i]) == 1
        torch.testing.assert_close(calls[i][0], literal_rms(t['streams_after_attention'], model.layers[i].ffn_norm))
        torch.testing.assert_close(t['streams_after_attention'], t['streams_before']+t['attention_updates'])
        torch.testing.assert_close(t['streams_after'], t['streams_after_attention']+t['ffn_updates'])
        assert t['side_writes_active'] is True
    torch.testing.assert_close(result.hidden, model.final_norm(result.traces[-1]['streams_after'].sum(-2)))
    for h in handles: h.remove()


@pytest.mark.parametrize('precision', ['fp64', 'bf16'])
def test_all_attention_and_ffn_blocks_open_including_last_layer(precision):
    model = JointFFNDecoder(C, 1001, replace(RT, precision=precision))
    opt = optimizer_for(model, TrainConfig(lr=.001))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ids = torch.arange(16).reshape(2, 8) % C.vocab
    model.loss(ids, (ids+1) % C.vocab).loss.backward()
    for layer in model.layers:
        matrices = [layer.output.weight, *(m.weight for m in layer.side_outputs)]
        matrices += list(layer.joint_ffn.read.weight.grad.split(C.width, 1))
        matrices += list(layer.joint_ffn.write.weight.grad.split(C.width, 0))
        for p in matrices[:4]: assert p.grad is not None and torch.count_nonzero(p.grad) > 0
        for g in matrices[4:]: assert torch.count_nonzero(g) > 0
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    opt.step()
    for n, p in model.named_parameters():
        if '.joint_ffn.' in n or '.side_outputs.' in n or n.endswith('.output.weight'):
            assert not torch.equal(before[n], p), n
    expected = torch.float64 if precision == 'fp64' else torch.float32
    result = model(ids, return_logits=True, trace=True)
    assert result.hidden.dtype == result.logits.dtype == expected
    assert all(t['streams_after'].dtype == expected for t in result.traces)


@pytest.mark.parametrize('chunk', [1, 2, 4])
def test_cache_history_causality_and_repeat(chunk):
    model = JointFFNDecoder(C, 1001, RT).eval()
    perturb_outputs(model)
    x = torch.arange(16).reshape(2, 8) % C.vocab
    with torch.no_grad():
        full = model(x, return_logits=True, use_cache=True)
        assert torch.equal(full.logits, model(x, return_logits=True).logits)
        y = x.clone(); y[:, 4:] = (y[:, 4:]+3) % C.vocab
        assert torch.equal(full.logits[:, :4], model(y, return_logits=True).logits[:, :4])
        cache, pieces = None, []
        for start in range(0, 8, chunk):
            old = copy.deepcopy(cache)
            out = model(x[:, start:start+chunk], cache=cache, use_cache=True, return_logits=True)
            if cache is not None:
                for a, b in zip(cache.layers, old.layers):
                    assert torch.equal(a.main.key, b.main.key) and torch.equal(a.main.value, b.main.value)
            cache = out.cache
            pieces.append(out.logits)
        torch.testing.assert_close(torch.cat(pieces, 1), full.logits, rtol=2e-10, atol=2e-10)
        for a, b in zip(cache.layers, full.cache.layers):
            torch.testing.assert_close(a.main.key, b.main.key, rtol=2e-10, atol=2e-10)
            torch.testing.assert_close(a.main.value, b.main.value, rtol=2e-10, atol=2e-10)
        assert sum(k.main.key.numel()+k.main.value.numel() for k in cache.layers) == C.layers*2*2*8*C.width
        with pytest.raises(ValueError): model(x[:, :1], cache=cache)


@pytest.mark.parametrize('micro', [1, 2])
def test_cpu_full_state_next_update_recovery_with_synthetic_cursor(micro):
    cfg = TrainConfig(seed=1001, lr=.001, batch=2, context=8, nominal_tokens=64)
    rt = replace(RT, micro_batch=micro)
    model = JointFFNDecoder(C, 1001, rt)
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
    expected_draws = (random.random(), np.random.random(), torch.rand(3))
    expected_step = train_step(model, optimizer, *stream.next(), cfg, 1)
    restored = JointFFNDecoder(C, 1001, rt)
    restored_optimizer, restored_stream = optimizer_for(restored, cfg), SyntheticCursor()
    buffer.seek(0); saved = torch.load(buffer, weights_only=False)
    assert restore_training(saved, restored, restored_optimizer, restored_stream, identity) == (1, .1)
    equal_tree(expected_draws, (random.random(), np.random.random(), torch.rand(3)))
    assert expected_step == train_step(restored, restored_optimizer, *restored_stream.next(), cfg, 1)
    equal_tree(model.state_dict(), restored.state_dict())
    equal_tree(optimizer.state_dict(), restored_optimizer.state_dict())
    assert stream.state_dict() == restored_stream.state_dict()
    with pytest.raises(RuntimeError):
        restore_training(saved, restored, restored_optimizer, restored_stream, {**identity, 'changed': True})


def test_checkpointed_head_matches_plain_head_loss_and_gradient():
    model = JointFFNDecoder(C, 1001, replace(RT, checkpoint_head=True, output_chunk=3))
    reference = JointFFNDecoder(C, 1001, replace(RT, checkpoint_head=False, output_chunk=3))
    x = torch.arange(16).reshape(2, 8) % C.vocab
    y = (x+1) % C.vocab
    a, b = model.loss(x, y).loss, reference.loss(x, y).loss
    assert torch.equal(a, b)
    a.backward(); b.backward()
    for p, q in zip(model.parameters(), reference.parameters()): assert torch.equal(p.grad, q.grad)


def test_compiled_and_invalid_execution_rejected():
    with pytest.raises(ValueError): JointFFNDecoder(C, runtime=replace(RT, compiled=True))
    with pytest.raises(ValueError): JointFFNDecoder(C, runtime=replace(RT, prefetch=1))
    with pytest.raises(ValueError): JointFFNDecoder(C, runtime=replace(RT, head_precision='bf16'))
