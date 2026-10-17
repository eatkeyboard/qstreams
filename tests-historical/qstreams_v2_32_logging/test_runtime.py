import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import pytest
from qstreams_v2_32 import jobs, operations, artifacts
from qstreams_v2_32.budget import Deadline
from qstreams_v2_32.validation import CandidateRejected
from qstreams_v2_32_logging import runtime as r
from qstreams_v2_32_logging.evidence import atomic,sha,Journal,CURRENT
from qstreams_v2_32_logging.queue import failure_context,queue


def make_task(tmp_path):
    task={'root':str(tmp_path),'source':'fixture-source','parent_pid':os.getppid(),
          'lock_started':'fixture','arguments':{'mode':'validate','condition':'L32_F_G_bal'},
          'output':str(tmp_path/'jobs/a.result.json')}
    atomic(tmp_path/'jobs/a.json',task)
    atomic(tmp_path/'writer.lock',{'pid':os.getppid(),'started':'fixture'})
    return tmp_path/'jobs/a.json',task


@pytest.mark.parametrize('exc,kind',[(CandidateRejected('gradient rejected'),'correctness'),
    (FloatingPointError('NaN gradient'),'nonfinite'),(RuntimeError('shape mismatch'),'hard_failure')])
def test_worker_keeps_classification_and_exception(tmp_path,monkeypatch,exc,kind):
    job,task=make_task(tmp_path)
    monkeypatch.setattr(jobs,'source_manifest',lambda:{'sha256':'fixture-source'})
    def dispatch(*args):
        CURRENT.get().record('gradient_comparison',whole_model=.007,tensor_exceedances=1)
        raise exc
    monkeypatch.setattr(operations,'dispatch',dispatch)
    monkeypatch.setattr(r,'_original_worker',jobs.worker)
    with pytest.raises(type(exc),match=str(exc)):r.worker(job)
    result=json.loads(Path(task['output']).read_text())
    assert result['kind']==kind and result['status']=='failed'
    assert result['exception']['message']==str(exc)
    assert Path(result['diagnostics']['path']).is_file()
    j=json.loads(Path(result['diagnostics']['path']).read_text())
    assert j['status']=='failed'
    assert 'gradient_comparison' in [e['stage'] for e in j['events']]
    before=sha(task['output'])
    with pytest.raises(RuntimeError,match='immutable'):r.worker(job)
    assert sha(task['output'])==before


def test_worker_pre_dispatch_identity_error_persists(tmp_path,monkeypatch):
    job,task=make_task(tmp_path)
    monkeypatch.setattr(jobs,'source_manifest',lambda:{'sha256':'changed'})
    monkeypatch.setattr(r,'_original_worker',jobs.worker)
    with pytest.raises(RuntimeError,match='identity changed'):r.worker(job)
    row=json.loads(Path(task['output']).read_text())
    assert row['kind']=='hard_failure' and 'identity changed' in row['exception']['message']


@pytest.mark.parametrize('kind',['worker_exit','compile_timeout','budget_deadline','correctness'])
def test_parent_retains_context_and_clears_dead_active_record(tmp_path,monkeypatch,kind):
    output=tmp_path/'jobs/a.result.json'
    row={'status':'failed','kind':kind,'error':'precise cause'}
    atomic(tmp_path/'active-worker.json',{'job':'a','pid':999999999,'started':'2026-09-23T00:00:00+00:00'})
    (tmp_path/'jobs').mkdir(exist_ok=True);(tmp_path/'jobs/a.log').write_text('worker traceback\nlast measured component')
    atomic(tmp_path/'jobs/a.compile.json',{'active':True,'start':123.,'limit_seconds':600})
    def original(*args,**kwargs):
        atomic(output,row);raise jobs.JobFailure(row)
    monkeypatch.setattr(r,'_original_run_job',original)
    monkeypatch.setattr(r,'process_alive',lambda pid:False)
    with pytest.raises(jobs.JobFailure,match='precise cause'):r.run_job(tmp_path,'a',{})
    assert json.loads(output.read_text())==row
    active=json.loads((tmp_path/'active-worker.json').read_text())
    assert active['status']=='failed' and active['running'] is False
    evidence=json.loads(next((tmp_path/'parent-failures').glob('*.json')).read_text())
    assert evidence['kind']==kind and 'last measured' in evidence['log_tail']
    assert evidence['compile_guard']['limit_seconds']==600


def test_prior_failure_is_not_rewritten_or_retried(tmp_path,monkeypatch):
    output=tmp_path/'jobs/a.result.json';row={'status':'failed','kind':'correctness','error':'old failure'}
    atomic(output,row);before=sha(output)
    def original(*a,**kw):raise jobs.JobFailure(row)
    monkeypatch.setattr(r,'_original_run_job',original)
    with pytest.raises(jobs.JobFailure):r.run_job(tmp_path,'a',{})
    assert sha(output)==before
    assert json.loads(next((tmp_path/'parent-failures').glob('*.json')).read_text())['original_receipt_existed']


def test_live_worker_record_is_not_cleared(tmp_path,monkeypatch):
    p=tmp_path/'active-worker.json';row={'job':'a','pid':os.getpid()};atomic(p,row)
    monkeypatch.setattr(r,'process_alive',lambda pid:True)
    r.terminal_worker_state(tmp_path,'a',{'status':'failed'})
    assert json.loads(p.read_text())==row


def test_failed_evidence_commit_cannot_leave_reusable_success(tmp_path,monkeypatch):
    job,task=make_task(tmp_path)
    def original(*args):
        atomic(task['output'],{'status':'complete','source':'fixture-source','arguments':task['arguments'],'result':{'passed':True}})
        return {'passed':True}
    monkeypatch.setattr(r,'_original_worker',original)
    monkeypatch.setattr(Journal,'finish',lambda *args,**kw:(_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError,match='disk full'):r.worker(job)
    row=json.loads(Path(task['output']).read_text())
    assert row['status']=='failed' and row['kind']=='evidence_io'


def test_queue_budget_gate_prevents_launch(tmp_path,monkeypatch):
    from qstreams_v2_32.budget import Ledger
    monkeypatch.setattr(Ledger,'__init__',lambda *a,**k:None)
    monkeypatch.setattr(Ledger,'check',lambda *a,**k:(_ for _ in ()).throw(Deadline('budget exhausted')))
    with patch('subprocess.Popen') as launch:
        with pytest.raises(Deadline):queue(tmp_path)
    launch.assert_not_called()
    row=json.loads(next((tmp_path/'parent-failures').glob('*.json')).read_text())
    assert row['launched'] is False
    assert not (tmp_path/'queue.lock').exists()


def test_queue_does_not_mislabel_old_tensor_failure_as_new_budget_error(tmp_path,monkeypatch):
    atomic(tmp_path/'failures/develop-new.json',{'command':'develop','at':'2026-09-23T01:00:00+00:00','error':'Deadline: budget exhausted'})
    atomic(tmp_path/'active-worker.json',{'job':'old','pid':1,'started':'2026-09-22T00:00:00+00:00'})
    atomic(tmp_path/'jobs/old.result.json',{'error':'old gradient failure'})
    monkeypatch.setattr('qstreams_v2_32_logging.queue.process_alive',lambda pid:False)
    row=failure_context(tmp_path,'develop','2026-09-23T00:00:00+00:00')
    assert row['stage_failure']['error']=='Deadline: budget exhausted'
    assert row['last_worker']['historical'] is True


def test_worker_child_entry_inherits_logging_overlay(monkeypatch):
    with patch('subprocess.Popen',return_value='child') as popen:
        got=r.SubprocessProxy().Popen(['python','-B','-m','qstreams_v2_32','_worker','job'])
    assert got=='child'
    assert popen.call_args[0][0][3]=='qstreams_v2_32_logging'


def test_real_process_liveness_probe():
    assert r.process_alive(os.getpid()) is True
    p=subprocess.Popen([sys.executable,'-c','pass']);p.wait()
    assert r.process_alive(p.pid) is False


def test_real_entry_keeps_formal_denial_and_requires_source_pin(tmp_path):
    repo=Path(__file__).resolve().parents[2]
    env={**os.environ,'PYTHONPATH':str(repo/'src'),'QSTREAMS_V2_LOGGING_SHA':r.operations_manifest()['sha256']}
    status=subprocess.run([sys.executable,'-m','qstreams_v2_32_logging','--root',str(tmp_path),'status'],
                          capture_output=True,text=True,env=env,timeout=45)
    assert status.returncode==0,status.stderr
    assert json.loads(status.stdout)['formal_training_authorized'] is False
    env['QSTREAMS_V2_LOGGING_SHA']='wrong'
    wrong=subprocess.run([sys.executable,'-m','qstreams_v2_32_logging','--root',str(tmp_path),'status'],
                         capture_output=True,text=True,env=env,timeout=45)
    assert wrong.returncode!=0 and 'source identity required' in wrong.stderr
    assert not (tmp_path/'formal-ledger.json').exists()


def test_compile_guard_retains_start_and_failure_after_original_guard_closes(tmp_path,monkeypatch):
    from qstreams_v2_32.compile_guard import compilation_guard as original_guard
    monkeypatch.setattr(r,'_original_guard',original_guard)
    monkeypatch.setenv('QSTREAMS_V2_32_COMPILE_GUARD',str(tmp_path/'guard.json'))
    j=Journal(tmp_path/'guard-events',{});token=CURRENT.set(j)
    try:
        with pytest.raises(RuntimeError,match='compile exploded'):
            with r.compilation_guard(True):raise RuntimeError('compile exploded')
    finally:CURRENT.reset(token)
    state=json.loads(j.path.read_text());stages=[e['stage'] for e in state['events']]
    assert stages==['created','compile_call_start','compile_call_failed']
    assert json.loads((tmp_path/'guard.json').read_text())['active'] is False
    last=json.loads((j.directory/state['events'][-1]['path']).read_text())
    assert last['seconds']>=0 and last['exception']['message']=='compile exploded'


def test_parent_evidence_read_failure_does_not_replace_worker_exception(tmp_path,monkeypatch):
    atomic(tmp_path/'jobs/a.result.json',{'status':'failed','error':'gradient rejected'})
    def original(*a,**kw):raise RuntimeError('original worker failure')
    monkeypatch.setattr(r,'_original_run_job',original)
    monkeypatch.setattr(r,'sha',lambda p:(_ for _ in ()).throw(PermissionError('evidence unreadable')))
    with pytest.raises(RuntimeError,match='original worker failure'):r.run_job(tmp_path,'a',{})
    row=json.loads(next((tmp_path/'parent-failures').glob('*.json')).read_text())
    assert row['exception']['message']=='original worker failure'
    assert row['evidence_collection_error']['type']=='PermissionError'


def test_malformed_active_state_cannot_mask_queue_failure(tmp_path):
    atomic(tmp_path/'active-worker.json',{'pid':'truncated'})
    row=failure_context(tmp_path,'develop','2026-09-23T00:00:00+00:00')
    assert row['evidence_read_errors']
