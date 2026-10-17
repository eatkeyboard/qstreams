import copy
import math

import pytest
import torch
from torch.nn import functional as F

from qstreams_v2_32.config import ModelConfig, RuntimeConfig
from qstreams_v2_32.training import configure_numerics, rng_state
from qstreams_attn_transfer_r3.model import JointFFNDecoder
from qstreams_attn_transfer_r5.model import IndependentFFNDecoder
from qstreams_attn_transfer_tc1.model import PrunedJointFFNDecoder, PrunedIndependentFFNDecoder
from qstreams_signed_ffn_v1.qualification import same_tree
from qstreams_signed_ffn_v1.directions import (
    Target, NativeWriteAdapter, evaluation_copy, inventory, targets_from_inventory,
    signed_field, forward_ce, finite_difference, preserved_state,
)
from qstreams_signed_ffn_v1.recompute import review_field, paired_response, seed_summary
from qstreams_signed_ffn_v1.plan import CONDITIONS, arms

CLASSES = (JointFFNDecoder, PrunedJointFFNDecoder, IndependentFFNDecoder, PrunedIndependentFFNDecoder)
X = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
Y = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])


@pytest.fixture(autouse=True)
def deterministic():
    configure_numerics(102, "cpu")


def model(cls, precision="fp64"):
    m = cls(ModelConfig.tiny(), 1001, RuntimeConfig(precision=precision))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(.01*torch.randn_like(p))
    return m


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("precision", ("fp64", "fp32", "bf16"))
def test_noop_native_and_unit_gain_exact(cls, precision):
    m = model(cls, precision)
    with preserved_state(m), torch.no_grad():
        original = m(X, return_logits=True, trace=True)
        with NativeWriteAdapter(m) as a:
            actual = m(X, return_logits=True, trace=True)
            a.complete()
        with torch.enable_grad(), NativeWriteAdapter(m, gradient=True) as a:
            unit = m(X, return_logits=True, trace=True)
            a.complete()
    assert torch.equal(original.logits, actual.logits)
    assert torch.equal(original.logits, unit.logits)
    for before, after in zip(original.traces, actual.traces):
        assert torch.equal(before["ffn_updates"], after["ffn_updates"])
        assert torch.equal(before["attention_updates"], after["attention_updates"])


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("gain", (0., .5, 2.))
def test_single_destination_exact_formula_and_other_operations_preserved(cls, gain):
    m = model(cls)
    target = Target(1, (2,))
    with preserved_state(m), torch.no_grad():
        original = m(X, return_logits=True, trace=True)
        with NativeWriteAdapter(m, target, gain):
            changed = m(X, return_logits=True, trace=True)
    for i in range(2):
        assert torch.equal(original.traces[i]["attention_updates"], changed.traces[i]["attention_updates"])
    assert torch.equal(original.traces[0]["streams_after"], changed.traces[0]["streams_after"])
    old, new = original.traces[1], changed.traces[1]
    expected = old["ffn_updates"].clone()
    expected[..., 2, :] *= gain
    assert torch.equal(expected, new["ffn_updates"])
    assert torch.equal(new["streams_after"], old["streams_after_attention"]+expected)
    # Subsequent attention and FFN recompute on the changed state; no stale cache.
    assert not torch.equal(original.logits, changed.logits) if gain != 1 else True


@pytest.mark.parametrize("cls", CLASSES)
def test_autograd_dot_and_independent_finite_difference_all_live_destinations(cls):
    m = model(cls)
    field = signed_field(m, X, Y)
    assert review_field(field) > 50
    for target in targets_from_inventory(inventory(m)):
        derivative = math.fsum(r["ce_gain_derivative"] for r in field["rows"]
                              if r["layer"] == target.layer+1 and r["slot"] in target.slots)
        for epsilon in (1e-4, 2e-4):
            fd = finite_difference(m, X, Y, target, epsilon)
            assert fd["ce_gain_derivative_fd"] == pytest.approx(derivative, rel=2e-5, abs=2e-9)
    for r in field["rows"]:
        assert r["ce_gain_derivative"] == pytest.approx(r["autograd_gain_derivative"], rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_direction_field_finite_native_precision(cls, precision):
    m = model(cls, precision)
    field = signed_field(m, X, Y)
    assert review_field(field) > 50
    assert field["baseline_ce"] == forward_ce(m, X, Y)
    for r in field["rows"]:
        assert r["ce_gain_derivative"] == pytest.approx(r["autograd_gain_derivative"], rel=2e-5, abs=2e-8)


@pytest.mark.parametrize("cls", CLASSES)
def test_sum_derivative_but_finite_effect_not_forced_additive(cls):
    m = model(cls)
    field = signed_field(m, X, Y)
    first = [r for r in field["rows"] if r["layer"] == 1]
    assert field["layer_joint_signed_utility"][0] == pytest.approx(sum(r["signed_utility"] for r in first))
    base = forward_ce(m, X, Y)
    joint = forward_ce(m, X, Y, Target(0, (0, 1, 2, 3)), 0)-base
    marginal = sum(forward_ce(m, X, Y, Target(0, (s,)), 0)-base for s in range(4))
    assert abs(joint-marginal) > 1e-10


@pytest.mark.parametrize("cls", (PrunedJointFFNDecoder, PrunedIndependentFFNDecoder))
def test_actual_pruned_inventory_not_zero_padding(cls):
    m = model(cls)
    assert inventory(m)[-1] == (0,)
    field = signed_field(m, X, Y)
    assert [r["slot"] for r in field["rows"] if r["layer"] == 3] == [0]
    with pytest.raises(ValueError):
        NativeWriteAdapter(m, Target(2, (1,)), .5)
    with pytest.raises(ValueError):
        NativeWriteAdapter(m, Target(2, (0, 1, 2, 3)), .5)


@pytest.mark.parametrize("cls", CLASSES)
def test_state_rng_gradients_flags_and_hooks_survive_success_and_error(cls):
    m = model(cls)
    m.layers[0].eval()
    before = copy.deepcopy(m.state_dict())
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    flags, reqs, grads = [x.training for x in m.modules()], [p.requires_grad for p in m.parameters()], [p.grad.clone() for p in m.parameters()]
    rng = rng_state()
    signed_field(m, X, Y)
    with pytest.raises(RuntimeError):
        with preserved_state(m), NativeWriteAdapter(m):
            torch.rand(2)
            raise RuntimeError("expected fixture error")
    assert flags == [x.training for x in m.modules()]
    assert reqs == [p.requires_grad for p in m.parameters()]
    assert same_tree(rng, rng_state())
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert all(torch.equal(p.grad, g) for p, g in zip(m.parameters(), grads))
    assert all(not layer.joint_ffn._forward_hooks for layer in m.layers)
    other = evaluation_copy(m)
    assert all(p.grad is None and not p.requires_grad for p in other.parameters())


def test_zero_write_is_zero_direction_not_defined_cosine():
    m = model(JointFFNDecoder)
    with torch.no_grad():
        m.layers[0].joint_ffn.write.weight.zero_()
    field = signed_field(m, X, Y)
    for r in field["rows"][:4]:
        assert r["signed_utility"] == 0 and not r["cosine_defined"]
        assert r["benefit_cosine"] is None
    review_field(field)


def test_bad_targets_gains_and_legacy_main_rejected():
    m = model(JointFFNDecoder)
    for gain in (-1, 3, math.nan, math.inf):
        with pytest.raises(ValueError):
            NativeWriteAdapter(m, Target(0, (0,)), gain)
    with pytest.raises(ValueError):
        NativeWriteAdapter(m, None, .5)
    with pytest.raises(ValueError):
        NativeWriteAdapter(m, Target(0, (0, 2)), .5)
    old = IndependentFFNDecoder(ModelConfig.tiny(), readout="main")
    with pytest.raises(ValueError):
        inventory(old)


def test_manifest_counts_and_seed_arithmetic():
    assert [len(arms(mode)) for _, mode in CONDITIONS] == [481, 457, 481, 457]
    assert sum(len(arms(mode)) for _, mode in CONDITIONS)*3 == 5628
    for _, mode in CONDITIONS:
        rows = arms(mode)
        assert len({r["name"] for r in rows}) == len(rows)
        assert sum(r["gain"] == 1 for r in rows) == 1
    result = paired_response(3., 3.1, .2, .5)
    assert result["delta_ce"] == pytest.approx(.1)
    assert result["prediction_residual"] == pytest.approx(0)
    s = seed_summary({1001: -1., 2002: 0., 3003: 1.})
    assert s["mean"] == 0 and s["sample_sd"] == 1
    with pytest.raises(ValueError):
        seed_summary({0: 1, 1: 2, 2: 3})
