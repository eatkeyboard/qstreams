from pathlib import Path
from types import SimpleNamespace
import pytest
from qstreams_attn_transfer_run import qualification as q
from qstreams_attn_transfer_run.storage import write_json, read_json
from qstreams_attn_transfer_run.plan import qualification_plan


class Guard:
    cap_hours = 6
    def check(self): pass
    def remaining_seconds(self): return 21000


def fake_preflight(monkeypatch, tmp_path):
    monkeypatch.setattr(q, 'verify_f1_acceptance', lambda *args: None)
    monkeypatch.setattr(q, '_guard', lambda *args: Guard())
    monkeypatch.setattr(q, 'source_manifest', lambda: {'sha256': 'fixture-source'})
    monkeypatch.setattr(q.shutil, 'disk_usage', lambda _: SimpleNamespace(free=500*2**30))
    auth = tmp_path/'auth.json'; write_json(auth, {'f1_acceptance_sha256': 'accepted'})
    return auth


def test_supervisor_exact66_candidates_then33_common_full_dev_and_no_train(monkeypatch, tmp_path):
    auth = fake_preflight(monkeypatch, tmp_path); calls = []
    plan = qualification_plan()
    def process(command, **kwargs):
        calls.append(command); i = int(command[command.index('--job-index')+1]); job = plan['jobs'][i]
        folder = tmp_path/'qualification'/job['job_key']; folder.mkdir(parents=True, exist_ok=True)
        if command[4] == '_candidate':
            write_json(folder/'result.json', {**job, 'status': 'passed',
                'seconds_per_step_repeats': [1 if job['micro_batch'] == 32 else 2]*3})
        elif command[4] == '_full-dev': write_json(folder/'full-dev-cost.json', {'seconds': 80})
        else: raise AssertionError(command)
        assert kwargs['timeout'] == 600
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(q.subprocess, 'run', process)
    result = q.run_suite(tmp_path, auth, 'auth', tmp_path/'binding', tmp_path/'acceptance', 'accepted')
    assert len(calls) == 99 and sum(c[4] == '_candidate' for c in calls) == 66
    assert all(c[4] in ('_candidate', '_full-dev') for c in calls)
    assert result['micro_batch'] == 32 and result['production_launch_authorized'] is False
    assert all(r['full_dev_seconds'] == 80 for r in result['receipts'] if r['micro_batch'] == 32)
    assert not (tmp_path/'writer.lock').exists()


def test_worker_failure_does_not_retry_or_advance(monkeypatch, tmp_path):
    auth = fake_preflight(monkeypatch, tmp_path); calls = []
    def process(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1, stdout='', stderr='fixture hard failure')
    monkeypatch.setattr(q.subprocess, 'run', process)
    with pytest.raises(RuntimeError): q.run_suite(tmp_path, auth, 'auth', tmp_path/'binding', tmp_path/'acceptance', 'accepted')
    assert len(calls) == 1 and not (tmp_path/'qualification-summary.json').exists()


@pytest.mark.parametrize('changed', ['micro', 'order', 'data', 'authorization', 'quote', 'coverage'])
def test_production_freeze_rejects_changed_or_missing_prerequisite(changed):
    from qstreams_attn_transfer.config import run_order
    from qstreams_attn_transfer_run.freeze import validate_freeze
    from qstreams_attn_transfer_run.identity import make_identity, PROTOCOL_SHA
    from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
    from qstreams_attn_transfer_run.plan import complete_quote
    from .test_entry import mock_receipts
    ident = make_identity('HC', 'base', ModelConfig(layers=16),
        TrainConfig(variant='HC', seed=1001, lr=.001, nominal_tokens=299991040),
        RuntimeConfig(micro_batch=32), source='source', data={'binding_file_sha256': 'data'},
        environment={'gpu': 'fixture'}, phase='train', authorization='auth', freeze='freeze')
    receipts = mock_receipts()
    value = {'schema': 'at1-production-freeze-r1', 'source': 'source', 'protocol_file_sha256': PROTOCOL_SHA,
        'authorization_sha256': 'auth', 'plan_sha256': qualification_plan()['sha256'],
        'data_binding_file_sha256': 'data', 'run_order': run_order(), 'micro_batch': 32,
        'qualification_receipts': receipts, 'complete_quote': complete_quote(receipts, 2, .001),
        'source_bound_CPU_passed': True, 'all_final_audits_before_final_dev': True,
        'storage_coverage_passed': True, 'resource_coverage_passed': True}
    guard = SimpleNamespace(source='source', authorization='auth')
    validate_freeze(value, ident, guard)
    if changed == 'micro': value['micro_batch'] = 16
    elif changed == 'order': value['run_order'].reverse()
    elif changed == 'data': value['data_binding_file_sha256'] = 'different'
    elif changed == 'authorization': value['authorization_sha256'] = 'missing'
    elif changed == 'quote': value['complete_quote']['total_hours_including_qualification'] = 0
    elif changed == 'coverage': value['resource_coverage_passed'] = False
    with pytest.raises(RuntimeError): validate_freeze(value, ident, guard)
