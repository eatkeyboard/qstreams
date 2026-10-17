from datetime import datetime, timedelta, timezone
import copy
import pytest
import torch
from qstreams_v2_32.training import rng_state, optimizer_for, train_step
from qstreams_v2_32.config import TrainConfig
from qstreams_v2_32.data import BatchStream
from qstreams_attn_transfer_run.state import build_model
from qstreams_attn_transfer_run.numerical import audit, _inference_checks, inference_backend_receipt
from qstreams_attn_transfer_run.resources import ResourceGuard
from qstreams_attn_transfer_run.storage import write_json, read_json, writer
from qstreams_attn_transfer_run.identity import file_sha, PROTOCOL_SHA
from qstreams_attn_transfer_run.data import validate_binding, dataset
from .test_entry import identity, Dataset, equal_tree


@pytest.mark.parametrize('family,mode', [('HC', 'qkv_ffn_lora'), ('MHC', 'qkv_ffn_only_lora'), ('GR', 'merged')])
def test_private_numerical_audit_uses_same_mode_and_leaves_original_unchanged(family, mode):
    ident = identity(family, mode); model = build_model(ident)
    config = TrainConfig(**ident['train']); optimizer = optimizer_for(model, config)
    stream = BatchStream(Dataset(), 1001, 2); x, y, _ = stream._read(0)
    for step in range(2): train_step(model, optimizer, x, y, config, step)
    state, rng = copy.deepcopy(model.state_dict()), rng_state()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    result = audit(model, (x.token_ids, y.token_ids), Dataset('dev'))
    assert result['mode'] == mode and result['family'] == family and result['passed']
    assert result['inference']['caches']['token']['length'] == 8
    assert result['inference']['caches']['token']['ce']['passed']
    equal_tree(state, model.state_dict()); equal_tree(rng, rng_state())
    equal_tree(grads, {n: p.grad for n, p in model.named_parameters()})


def authorization(tmp_path):
    auth = {'project': 'qstreams-attn-transfer', 'phase': 'qualification', 'approved': True,
        'human_authorization': 'CPU fixture only; this file is not GPU authorization',
        'source': 'fixture', 'plan_sha256': 'plan', 'protocol_sha256': PROTOCOL_SHA,
        'F1_hours_transferred': 0, 'cap_hours': 1}
    path = tmp_path/'auth.json'; write_json(path, auth)
    return path


def test_resource_clock_cannot_reset_or_use_F1_balance(tmp_path):
    auth = authorization(tmp_path)
    guard = ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')
    original = (tmp_path/'qualification-clock.json').read_bytes()
    ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')
    assert original == (tmp_path/'qualification-clock.json').read_bytes()
    value = read_json(auth); value['cap_hours'] = 2; write_json(auth, value)
    with pytest.raises(RuntimeError): ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')
    value['F1_hours_transferred'] = 1; write_json(auth, value)
    with pytest.raises(RuntimeError): ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')


def test_expired_budget_and_missing_approval_are_rejected(tmp_path):
    auth = authorization(tmp_path)
    guard = ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')
    with pytest.raises(RuntimeError): guard.check(reserve_seconds=3601)
    clock = read_json(tmp_path/'qualification-clock.json')
    clock['start'] = (datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()
    write_json(tmp_path/'qualification-clock.json', clock)
    with pytest.raises(RuntimeError): ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')
    value = read_json(auth); value['approved'] = False; write_json(auth, value)
    with pytest.raises(RuntimeError): ResourceGuard(tmp_path, auth, file_sha(auth), source='fixture', plan_sha='plan', phase='qualification')


def test_writer_lock_excludes_second_worker(tmp_path):
    with writer(tmp_path, 'fixture'):
        with pytest.raises(FileExistsError):
            with writer(tmp_path, 'fixture'): pass
    assert not (tmp_path/'writer.lock').exists()


def test_test_and_holdout_datasets_always_denied():
    for split in ('test', 'holdout', '../train'):
        with pytest.raises(PermissionError): dataset({}, split, 1024)


def test_ce_checks_require_both_signed_mean_and_window_MAE():
    import numpy as np
    from qstreams_v2_32.numerical_helpers import ce_errors
    result = ce_errors(np.array([1.001, .999]), np.array([1., 1.]), .0005)
    assert result['mean_CE_abs'] < 1e-12 and result['mean_window_CE_abs'] > .0005
    assert not result['passed']


def test_actual_inference_and_cache_backend_receipt_binds_new_mode():
    model = build_model(identity('GR', 'qkv_ffn_only_lora'))
    ids = torch.randint(0, 41, (1, 8))
    result = inference_backend_receipt(model, ids)
    assert result['mode'] == 'qkv_ffn_only_lora'
    assert result['operators']['prefill'] and result['operators']['cached_decode']
    assert result['deterministic'] and not result['compiled']
