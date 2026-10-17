"""Independent untrimmed-main references and retained-task-graph checks."""
from dataclasses import replace
import io
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from qstreams_attn_transfer.model import TransferDecoder
from qstreams_attn_transfer_r2.model import FullOutputFFNDecoder
from qstreams_attn_transfer_r6.config import combined_order as old_order
from qstreams_attn_transfer_r7.config import (
    FULL_PARENT, NEW_CONDITIONS, PARENTS, VERSION, additional_order, combined_order,
    contrasts, parameter_count, removed_parameters, retained_slice,
)
from qstreams_attn_transfer_r7.model import build_model
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import configure_numerics, optimizer_for, rng_state, restore_rng

C = ModelConfig.tiny()
RT = RuntimeConfig(precision='fp64', checkpoint_head=False, micro_batch=2)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    configure_numerics(17, 'cpu')


def parent(family, mode, c=C, rt=RT, seed=1001):
    with torch.random.fork_rng(devices=[]):
        if mode == 'base_main':
            return TransferDecoder(c, family, 'base', seed, rt)
        return FullOutputFFNDecoder(c, family, FULL_PARENT, seed, rt)


def untrimmed_main(model, ids):
    """All original parent parameters/operations, only the final read is H0."""
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=model.runtime.precision == 'bf16'):
        h = torch.stack([model.embedding(ids)]*4, -2)
        positions = torch.arange(ids.shape[1])
        for layer in model.layers:
            h, _, _ = model._generic_layer(layer, h, positions, None, 0, False)
        return model.final_norm(h[..., 0, :])


def inputs(c=C, batch=3):
    ids = (torch.arange(batch*c.context).reshape(batch, c.context)*7+3) % c.vocab
    return ids, (ids+5) % c.vocab


def pair_with_stress(family, mode, precision):
    rt = replace(RT, precision=precision)
    old = parent(family, mode, rt=rt)
    g = torch.Generator().manual_seed(41)
    # Break initial equality/zero-LoRA degeneracies, including all last controllers.
    with torch.no_grad():
        for name, p in old.named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype)*.015)
    new = build_model(C, family, mode, runtime=rt)
    old_state = old.state_dict()
    new.load_state_dict({name: retained_slice(old_state[name], name, C, family)
                         for name in new.state_dict()}, strict=True)
    return old, new


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('seed', (1001, 2002, 3003))
def test_init_exact_retained_slices_rng_and_identity(family, mode, seed):
    before = torch.get_rng_state().clone()
    new = build_model(C, family, mode, seed, RT)
    assert torch.equal(before, torch.get_rng_state())
    old = parent(family, mode, seed=seed)
    state = old.state_dict()
    for name, p in new.state_dict().items():
        assert torch.equal(p, retained_slice(state[name], name, C, family)), name
    ident = new.transfer_identity()
    assert ident['family'] == family and ident['mode'] == mode and ident['version'] == VERSION
    assert ident['final_read'] == 'stream_zero_then_final_norm'
    assert ident['parent_mode'] == PARENTS[mode]
    assert ident['production_training_ready'] is False
    assert ident['terminal_pruning']['old_sum_or_untrimmed_checkpoint_accepted'] is False
    # Old checkpoint shape inventory cannot silently load into the trimmed model.
    with pytest.raises(RuntimeError):
        new.load_state_dict(state, strict=True)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('config', (C, ModelConfig(layers=16)))
def test_physical_parameter_count_and_terminal_inventory(family, mode, config):
    with torch.device('meta'):
        old = parent(family, mode, c=config)
        new = build_model(config, family, mode, runtime=RT)
    count = sum(p.numel() for p in new.parameters())
    assert count == parameter_count(config, family, mode)
    assert sum(p.numel() for p in old.parameters())-count == removed_parameters(config, family, mode)
    last = new.layers[-1]
    assert len(last.side_outputs) == (3 if mode != 'base_main' else 0)
    assert not hasattr(last, 'ffn_lora') or len(last.ffn_lora) == 0
    if mode != 'base_main':
        assert all(len(x.ffn_lora) == 3 for x in new.layers[:-1])
    ctrl = last.controllers[1]
    if family == 'MHC':
        assert ctrl.dynamic_projection.shape == (4*config.width, 21)
        assert ctrl.bias.shape == (21,) and ctrl.iterations == 20
    elif family == 'HC':
        assert ctrl.static_alpha.shape == (4, 2)
        assert ctrl.alpha_projection.shape == (config.width, 2)
    else:
        assert ctrl.write.weight.shape == (1, 4*config.width)


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('precision', ('fp64', 'bf16'))
def test_full_forward_and_retained_task_gradients(family, mode, precision):
    old, new = pair_with_stress(family, mode, precision)
    ids, targets = inputs(batch=8)
    a = old.logits(untrimmed_main(old, ids))
    b = new(ids, return_logits=True).logits
    if precision == 'fp64':
        torch.testing.assert_close(b, a, rtol=2e-10, atol=2e-11)
    rel = (b.double()-a.double()).norm()/a.double().norm().clamp_min(1e-30)
    assert rel <= .01
    ce = [F.cross_entropy(x.flatten(0, 1), targets.flatten(), reduction='none').reshape_as(targets)
          for x in (a, b)]
    diff = (ce[1]-ce[0]).double().mean(-1)
    assert diff.mean().abs() <= .0005 and diff.abs().mean() <= .0005
    ce[0].mean().backward()
    ce[1].mean().backward()
    originals = dict(old.named_parameters())
    e2, r2 = 0., 0.
    for name, p in new.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        reference = retained_slice(originals[name].grad, name, C, family)
        if precision == 'fp64':
            torch.testing.assert_close(p.grad, reference, rtol=2e-8, atol=3e-11)
        error, norm = (p.grad.double()-reference.double()).norm(), reference.double().norm()
        assert error <= .12*norm+2e-6*math.sqrt(p.numel()), name
        e2 += float(error)**2
        r2 += float(norm)**2
    assert math.sqrt(e2/max(r2, 1e-30)) <= .025


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_discarded_parameters_have_zero_task_gradient(family, mode):
    old, _ = pair_with_stress(family, mode, 'fp64')
    ids, target = inputs()
    F.cross_entropy(old.logits(untrimmed_main(old, ids)).flatten(0, 1), target.flatten()).backward()
    prefix = f'layers.{C.layers-1}'
    ctrl = old.layers[-1].controllers[1]
    if family == 'HC':
        assert torch.count_nonzero(ctrl.static_alpha.grad[:, 2:]) == 0
        assert torch.count_nonzero(ctrl.alpha_projection.grad[:, 2:]) == 0
        assert torch.count_nonzero(ctrl.static_beta.grad[1:]) == 0
    elif family == 'MHC':
        assert torch.count_nonzero(ctrl.dynamic_projection.grad[:, 5:8]) == 0
        assert torch.count_nonzero(ctrl.bias.grad[5:8]) == 0
        # The otherwise unobserved residual rows DO affect the retained row via Sinkhorn.
        grad = ctrl.dynamic_projection.grad[:, 8:].reshape(4*C.width, 4, 4)
        assert all(float(grad[:, i].norm()) > 0 for i in range(4))
    else:
        assert torch.count_nonzero(ctrl.write.weight.grad[1:]) == 0
    for name, p in old.named_parameters():
        if name.startswith(prefix+'.ffn_lora.'):
            assert p.grad is not None and torch.count_nonzero(p.grad) == 0
    # Full attention side outputs must remain: FFN reads their result.
    for output in old.layers[-1].side_outputs:
        assert float(output.weight.grad.norm()) > 0


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
@pytest.mark.parametrize('precision', ('fp64', 'bf16'))
def test_repeat_causal_cached_history_and_trace(family, mode, precision):
    _, model = pair_with_stress(family, mode, precision)
    model.eval()
    ids, _ = inputs(batch=2)
    with torch.no_grad():
        full = model(ids, return_logits=True, trace=True)
        repeated = model(ids, return_logits=True)
        assert torch.equal(full.logits, repeated.logits)
        changed = ids.clone()
        changed[:, 4:] = (changed[:, 4:]+7) % C.vocab
        caus = model(changed, return_logits=True).logits
        assert torch.equal(caus[:, :4], full.logits[:, :4])
        for chunk in (1, 2):
            cache, pieces = None, []
            for at in range(0, C.context, chunk):
                r = model(ids[:, at:at+chunk], cache=cache, use_cache=True, return_logits=True)
                cache = r.cache
                pieces.append(r.logits)
            joined = torch.cat(pieces, 1)
            assert cache.length == C.context
            if precision == 'fp64':
                torch.testing.assert_close(joined, full.logits, rtol=2e-10, atol=2e-11)
            else:
                assert (joined-full.logits).double().norm()/full.logits.double().norm() <= .01
                targets = (ids+5) % C.vocab
                ces = [F.cross_entropy(x.flatten(0,1), targets.flatten(), reduction='none').reshape_as(targets)
                       .double().mean(-1) for x in (joined, full.logits)]
                d = ces[0]-ces[1]
                assert d.mean().abs() <= .0005 and d.abs().mean() <= .0005
        prefix = model(ids[:, :4], use_cache=True).cache
        changed_history = model(changed[:, :4].roll(1, 1), use_cache=True).cache
        good = model(ids[:, 4:5], cache=prefix, return_logits=True).logits
        bad = model(ids[:, 4:5], cache=changed_history, return_logits=True).logits
        assert not torch.equal(good, bad)
        terminal = full.traces[-1]
        assert terminal['streams_after'].shape[-2] == 1
        assert terminal['streams_after_slots'] == [0]
        assert terminal['ffn_outputs'].shape[-2] == 1
        assert terminal['ffn_updates'].shape[-2] == 1
        assert terminal['streams_after_attention'].shape[-2] == 4


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_two_step_opening_and_serialized_next_update(family, mode):
    model = build_model(C, family, mode, runtime=RT)
    train = TrainConfig(variant=family, seed=1001, nominal_tokens=384, context=C.context,
                        batch=3, lr=.001)
    opt = optimizer_for(model, train)
    ids, targets = inputs()
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model.loss(ids, targets).loss
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            if '.ffn_lora.' in name:
                if step == 0 and name.endswith('.down_projection'):
                    assert float(p.grad.norm()) == 0
                elif step == 1 or name.endswith('.up_projection'):
                    assert float(p.grad.norm()) > 0, name
        if step == 1:
            # All retained core blocks, including every final attention output.
            for layer in model.layers:
                for block in layer.qkv.weight.grad.split(C.width, dim=0):
                    assert float(block.norm()) > 0
                for output in (layer.output, *layer.side_outputs):
                    assert float(output.weight.grad.norm()) > 0
                ffn = layer.ffns['0']
                assert torch.all(ffn.up.weight.grad.abs().sum(-1) > 0)
                assert torch.all(ffn.down.weight.grad.abs().sum(0) > 0)
            last = model.layers[-1].controllers[1]
            for name, p in last.named_parameters():
                assert float(p.grad.norm()) > 0, ('terminal_controller', family, name)
        task_snapshots = {name: p.detach().clone() for name, p in model.named_parameters()
                          if step == 1 and p.ndim >= 2 and float(p.grad.norm()) > 0}
        opt.step()
        if step == 1:
            for name, before in task_snapshots.items():
                assert not torch.equal(before, dict(model.named_parameters())[name]), name
    # Synthetic complete model/AdamW/RNG restart; not a production/data restore claim.
    buffer = io.BytesIO()
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': rng_state(),
                'method': model.transfer_identity()}, buffer)
    other = build_model(C, family, mode, runtime=RT)
    otheropt = optimizer_for(other, train)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=False)
    assert saved['method'] == other.transfer_identity()
    other.load_state_dict(saved['model'], strict=True)
    otheropt.load_state_dict(saved['optimizer'])
    for m, o in ((model, opt), (other, otheropt)):
        restore_rng(saved['rng'])
        o.zero_grad(set_to_none=True)
        m.loss(ids, targets).loss.backward()
        o.step()
    for name, p in model.state_dict().items():
        assert torch.equal(p, other.state_dict()[name]), name
    for key, entry in opt.state_dict()['state'].items():
        for name, value in entry.items():
            assert torch.equal(value, otheropt.state_dict()['state'][key][name])


def test_order_scope_and_independent_contrast_arithmetic():
    rows = additional_order()
    assert len(rows) == 18 and len({(r['family'],r['mode'],r['seed']) for r in rows}) == 18
    assert combined_order()[:144] == old_order() and len(combined_order()) == 162
    assert [(r['family'],r['mode']) for r in rows[:6]] == list(NEW_CONDITIONS)
    assert [(r['family'],r['mode']) for r in rows[6:12]] == list(reversed(NEW_CONDITIONS))
    assert [(r['family'],r['mode']) for r in rows[12:]] == list(NEW_CONDITIONS[3:]+NEW_CONDITIONS[:3])
    terms = contrasts()
    assert len(terms) == 9 and all(sum(x.values()) == 0 for x in terms.values())
    for family in ('HC', 'MHC', 'GR'):
        values = {f'{family}_base': 10., f'{family}_base_main': 9.,
                  f'{family}_{FULL_PARENT}': 8., f'{family}_{FULL_PARENT}_main': 5.}
        actual = {k: sum(values[n]*w for n,w in v.items())
                  for k,v in terms.items() if k.startswith(family+'_')}
        assert actual[f'{family}_base_main_minus_sum'] == -1
        assert actual[f'{family}_{FULL_PARENT}_main_minus_sum'] == -3
        assert actual[f'{family}_readout_by_full_background'] == -2


@pytest.mark.parametrize('family,mode', [('HC','full_main'), ('MHC','o_main'), ('MUDD','base_main')])
def test_undefined_choices_rejected(family, mode):
    with pytest.raises(ValueError):
        build_model(C, family, mode)


def test_compiled_path_rejected():
    with pytest.raises(ValueError):
        build_model(C, 'HC', 'base_main', runtime=replace(RT, compiled=True))


@pytest.mark.parametrize('family,mode', NEW_CONDITIONS)
def test_head_recomputation_retains_main_gradients(family, mode):
    plain = build_model(C, family, mode, runtime=RT)
    recomputed = build_model(C, family, mode, runtime=replace(RT, checkpoint_head=True, output_chunk=7))
    ids, target = inputs()
    a = plain.loss(ids, target).loss
    b = recomputed.loss(ids, target).loss
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    a.backward()
    b.backward()
    for name, p in plain.named_parameters():
        torch.testing.assert_close(p.grad, dict(recomputed.named_parameters())[name].grad,
                                   rtol=2e-8, atol=2e-11)


def test_saved_protocol_pins_the_confirmed_scope_and_no_gpu_authorization():
    path = Path(__file__).resolve().parents[2]/'protocol/qstreams-attn-transfer-r7.json'
    protocol = json.loads(path.read_text(encoding='utf-8'))
    assert protocol['scope']['combined_runs'] == 162
    assert protocol['scope']['additional_runs'] == 18
    assert protocol['scope']['combined_targets'] == 162*299991040
    assert protocol['additional_order'] == additional_order()
    assert protocol['combined_order'] == combined_order()
    assert protocol['statistics']['contrasts'] == contrasts()
    assert protocol['resources']['new_cap_granted'] is False
    assert protocol['resources']['existing_total_cap_hours'] == 240
    assert protocol['numerical_gates']['mhc_sinkhorn_iterations'] == 20
    assert protocol['numerical_gates']['SA1_CE1_EA1_inherited'] is False
    assert len(protocol['architectures']) == 6
    for (family, mode) in NEW_CONDITIONS:
        spec = protocol['architectures'][f'{family}_{mode}']
        assert spec['parameters'] == parameter_count(ModelConfig(layers=16), family, mode)
        assert spec['sum_reference'] == f'{family}_{PARENTS[mode]}'
