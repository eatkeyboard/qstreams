from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import time
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import at1_cost_extension as cx


def authority():
    auth = {'schema': 'at1-cost-extension-cx1', 'approved': True, 'human_authorization': '可以增加',
            'original_source': cx.SCIENCE, 'original_plan': cx.PLAN,
            'original_authorization_sha256': cx.OLD_AUTH, 'original_clock_sha256': cx.CLOCK,
            'data_binding_sha256': cx.DATA, 'resource_proposal_sha256': cx.PROPOSAL,
            'total_cap_hours': 15, 'candidate_watchdog_seconds': 600,
            'full_dev_watchdog_seconds': 2400, 'F1_hours_transferred': 0,
            'clock_reset': False, 'idle_exclusions': False,
            'production_training_authorized': False, 'scientific_retry': False}
    clock = {'start': cx.START.isoformat(), 'cap_hours': 6, 'authorization': cx.OLD_AUTH,
             'source': cx.SCIENCE, 'plan_sha256': cx.PLAN, 'F1_hours_transferred': 0}
    return auth, clock


@pytest.mark.parametrize('field,value', [
    ('approved', False), ('human_authorization', ''), ('original_source', 'wrong'),
    ('original_plan', 'wrong'), ('original_authorization_sha256', 'wrong'),
    ('original_clock_sha256', 'wrong'), ('data_binding_sha256', 'wrong'),
    ('resource_proposal_sha256', 'wrong'), ('total_cap_hours', 16),
    ('candidate_watchdog_seconds', 2400), ('full_dev_watchdog_seconds', 3000),
    ('F1_hours_transferred', 1), ('clock_reset', True), ('idle_exclusions', True),
    ('production_training_authorized', True), ('scientific_retry', True)])
def test_scope_rejects_unapproved_changes(field, value):
    auth, clock = authority(); auth[field] = value
    with pytest.raises(RuntimeError):
        cx.validate_resource_authority(auth, clock)


@pytest.mark.parametrize('field,value', [('start', (cx.START+timedelta(hours=1)).isoformat()),
    ('cap_hours', 15), ('authorization', 'new'), ('source', 'new'), ('plan_sha256', 'new'), ('F1_hours_transferred', 1)])
def test_original_clock_is_immutable(field, value):
    auth, clock = authority(); clock[field] = value
    with pytest.raises(RuntimeError):
        cx.validate_resource_authority(auth, clock)


def test_extended_budget_counts_original_elapsed_and_monotonic(monkeypatch):
    auth, clock = authority(); now = [cx.START + timedelta(hours=14)]; mono = [100.]
    monkeypatch.setattr(cx, 'datetime', SimpleNamespace(now=lambda _tz: now[0], fromisoformat=datetime.fromisoformat))
    monkeypatch.setattr(cx.time, 'monotonic', lambda: mono[0])
    guard = cx.ExtendedClock(auth, clock)
    assert guard.remaining_seconds() == 3600
    assert clock['cap_hours'] == 6
    now[0] = cx.START + timedelta(hours=10); mono[0] += 3601
    with pytest.raises(RuntimeError):
        guard.check()


def fixture_candidates(root):
    from qstreams_attn_transfer_run.identity import make_identity
    from qstreams_attn_transfer_run.plan import qualification_plan
    from qstreams_v2_32.config import ModelConfig, TrainConfig, RuntimeConfig
    from qstreams_attn_transfer.config import TARGETS
    jobs = qualification_plan()['jobs']
    for job in jobs:
        identity = make_identity(job['family'], job['mode'], ModelConfig(layers=16),
            TrainConfig(variant=job['family'], seed=1001, lr=.001, nominal_tokens=TARGETS),
            RuntimeConfig(micro_batch=job['micro_batch']), source=cx.SCIENCE,
            data={'fixture': True}, environment={'fixture': True}, phase='qualification', authorization=cx.OLD_AUTH)
        folder = root/'qualification'/job['job_key']; folder.mkdir(parents=True)
        checkpoint = folder/'checkpoint.pt'; checkpoint.write_bytes(b'fixture')
        row = {**job, 'status': 'passed', 'source': cx.SCIENCE,
            'resume_next_update_exact': True, 'branch_opening_passed': True,
            'checkpoint_sha256': cx.sha(checkpoint), 'final_bytes': checkpoint.stat().st_size,
            'seconds_per_step_repeats': [1., 1.1, 1.2]}
        if job['job_key'] == 'GR-o_ffn_lora-m32':
            row = {**job, 'status': 'oom', 'error': 'declared memory cap'}
        cx.write(folder/'result.json', row); cx.write(folder/'identity.json', identity)
        cx.write(folder/'checkpoint.sha256.json', {'sha256': cx.sha(checkpoint), 'bytes': checkpoint.stat().st_size})
    return jobs


def replace_json(p, value):
    p.write_text(json.dumps(value), encoding='ascii')


def test_common_candidate_requires_all33_and_retains_failed32(tmp_path):
    fixture_candidates(tmp_path)
    value = cx.candidate_admission(tmp_path)
    assert value['micro_batch'] == 16 and len(value['receipts']) == 66
    assert sum(r['status'] == 'oom' for r in value['receipts']) == 1
    assert not value['production_training_authorized']


@pytest.mark.parametrize('change', ['missing', 'family', 'status', 'opening', 'checkpoint_size', 'no_common'])
def test_admission_rejects_incomplete_or_changed_candidates(tmp_path, change):
    fixture_candidates(tmp_path)
    folder = tmp_path/'qualification/GR-o_ffn_lora-m16'; p = folder/'result.json'; row = cx.read(p)
    if change == 'missing':
        p.unlink()
    elif change == 'checkpoint_size':
        (folder/'checkpoint.pt').write_bytes(b'changed size')
    else:
        row.update({'family': 'HC'} if change == 'family' else {'status': 'unknown'} if change == 'status'
                   else {'branch_opening_passed': False} if change == 'opening' else {'status': 'oom'})
        replace_json(p, row)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        cx.candidate_admission(tmp_path)


@pytest.mark.parametrize('change', [{'tokens': 1048576}, {'identity_sha256': 'bad'}, {'seconds': 0}, {'seconds': float('inf')}])
def test_full_dev_receipt_must_be_complete_and_bound(change):
    value = {'tokens': 8388608, 'seconds': 300., 'identity_sha256': 'correct', **change}
    with pytest.raises(RuntimeError):
        cx.validate_cost_result(value, 'correct')


def test_cost_uses_same_single_eager_score_and_cannot_repeat(tmp_path, monkeypatch):
    import qstreams_attn_transfer_run.state as state
    import qstreams_attn_transfer_run.storage as storage
    import qstreams_attn_transfer_run.data as data
    import qstreams_attn_transfer_run.diagnostics as diagnostics
    import qstreams_v2_32.training as training
    import qstreams_v2_32.audits as audits
    import qstreams_v2_32.data as stream_module
    root = tmp_path/'old'; ext = tmp_path/'cx'; folder = root/'qualification/HC-base-m16'
    identity = {'sha256': 'fixture-id'}
    row = {'job_key': 'HC-base-m16', 'micro_batch': 16, 'status': 'passed'}
    cx.write(folder/'identity.json', identity); cx.write(folder/'result.json', row)
    admission = {'micro_batch': 16, 'receipts': [row], 'files': {'HC-base-m16': {
        'result_sha256': cx.sha(folder/'result.json'), 'identity_sha256': cx.sha(folder/'identity.json')}}}
    cx.write(ext/'candidate-admission.json', admission)
    calls = []; guard = object(); binding = object()
    monkeypatch.setattr(cx, 'verified_context', lambda *_: ({}, root, ext, guard, binding))
    monkeypatch.setattr(audits, 'require_gpu', lambda: calls.append('gpu'))
    monkeypatch.setattr(training, 'configure_numerics', lambda seed, device: calls.append((seed, device)))
    model = SimpleNamespace(load_state_dict=lambda weights, strict: calls.append(('load', weights, strict)))
    monkeypatch.setattr(state, 'build_model', lambda i, device: model if i == identity and device == 'cuda' else None)
    monkeypatch.setattr(storage, 'load_checkpoint', lambda p: {'identity': identity, 'model': 'weights'})
    monkeypatch.setattr(diagnostics, 'observational', lambda m: nullcontext())
    monkeypatch.setattr(data, 'dataset', lambda b, split, targets: (b, split, targets))
    monkeypatch.setattr(stream_module, 'BatchStream', lambda d, seed, batch, shuffle: (d, seed, batch, shuffle))
    def score(m, stream, ledger, phase):
        assert m is model and ledger is guard and phase == 'qualification'
        assert stream == ((binding, 'dev', 8388608), 0, 1, False)
        calls.append('score'); return {'tokens': 8388608, 'seconds': 321.}
    monkeypatch.setattr(training, 'score', score)
    digest = cx.sha(ext/'candidate-admission.json')
    cx.cost_worker(Path('authorization'), 'auth', 'HC-base-m16', digest)
    assert calls == ['gpu', (1001, 'cuda'), ('load', 'weights', True), 'score']
    with pytest.raises(FileExistsError):
        cx.cost_worker(Path('authorization'), 'auth', 'HC-base-m16', digest)
    assert calls.count('score') == 1
    with pytest.raises(RuntimeError, match='admission SHA'):
        cx.cost_worker(Path('authorization'), 'auth', 'HC-base-m16', 'wrong')


@pytest.mark.skipif(sys.platform != 'linux', reason='Real Linux signals validated on cloud CPU, no CUDA')
@pytest.mark.parametrize('exit_code', [0, 7])
def test_real_linux_boundary_waits_worker_and_prevents_next_launch(tmp_path, exit_code):
    worker = tmp_path/'worker.py'; parent = tmp_path/'parent.py'
    result = tmp_path/'result.json'; lock = tmp_path/'writer.lock'; next_job = tmp_path/'FORBIDDEN_NEXT_JOB'
    worker.write_text('import time,pathlib,sys\ntime.sleep(.6)\npathlib.Path(sys.argv[1]).write_text("{}")\nsys.exit(int(sys.argv[2]))\n')
    parent.write_text('import pathlib,subprocess,sys,json,os\nr=pathlib.Path(sys.argv[1])\n'
        '(r/"writer.lock").write_text(str(os.getpid()))\ntry:\n'
        ' p=subprocess.Popen([sys.executable,str(r/"worker.py"),str(r/"result.json"),sys.argv[2]])\n'
        ' (r/"child.json").write_text(json.dumps({"pid":p.pid}))\n'
        ' p.wait()\n (r/"FORBIDDEN_NEXT_JOB").write_text("bad")\nfinally:\n (r/"writer.lock").unlink()\n')
    with (tmp_path/'parent.log').open('w') as log:
        p = subprocess.Popen([sys.executable, str(parent), str(tmp_path), str(exit_code)], stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+5
            while not (tmp_path/'child.json').exists():
                assert time.monotonic() < deadline; time.sleep(.01)
            child_pid = cx.read(tmp_path/'child.json')['pid']
            if exit_code:
                with pytest.raises(RuntimeError, match='Boundary worker failed'):
                    cx.interrupt_after_worker(cx.process_info(p.pid), cx.process_info(child_pid), result, 10)
                # Failed worker is handed back to the original parent; the controller
                # itself never creates a replacement scientific worker.
                p.wait(timeout=5)
            else:
                receipt = cx.interrupt_after_worker(cx.process_info(p.pid), cx.process_info(child_pid), result, 10)
                p.wait(timeout=5)
                assert receipt['worker_was_not_interrupted'] and result.exists()
                assert not lock.exists() and not next_job.exists()
        finally:
            if p.poll() is None:
                p.kill(); p.wait()
