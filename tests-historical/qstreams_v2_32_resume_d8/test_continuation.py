from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch
import pytest
from qstreams_v2_32.artifacts import atomic_json, read_json
from qstreams_v2_32.config import CONDITIONS, LEARNING_RATES, RuntimeConfig, PILOT_TOKENS
from qstreams_v2_32.workflow import select_learning_rates, pilot_key
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32.budget import Deadline
from qstreams_v2_32_resume_d8 import development as d, resource as r
from qstreams_v2_32_resume_d8.policy import POLICY
from qstreams_v2_32_resume_d8.entry import ChildProxy, require_mode


def test_resource_extension_preserves_all_elapsed_time_and_exclusions():
    original = {'allocation_hours': 36, 'used_hours': 31.3, 'excluded_hours': 27.71004481,
                'physical_used_hours': 59.01004481, 'remaining_hours': 4.7, 'round_used_hours': 31.3}
    changed = r.reconcile(original)
    assert changed['allocation_hours'] == 42 and changed['remaining_hours'] == 42-31.3
    for k in ('used_hours', 'round_used_hours', 'excluded_hours', 'physical_used_hours'):
        assert changed[k] == original[k]
    assert not changed['clock_reset'] and changed['d8_additional_excluded_hours'] == 0
    later = r.reconcile({**original, 'used_hours': 32.3})
    assert later['remaining_hours'] == 42-32.3
    assert original['allocation_hours'] == 36


@pytest.mark.parametrize('mode', ['train', 'd7-impact', 'd6-impact', 'evaluate', 'approve-formal'])
def test_old_diagnostics_and_training_cannot_be_dispatched(mode):
    with pytest.raises(PermissionError): require_mode(mode)


@pytest.mark.parametrize('module', ['qstreams_v2_32', 'qstreams_v2_32_logging',
    'qstreams_v2_32_resume_d4', 'qstreams_v2_32_resume_d5', 'qstreams_v2_32_resume_d6', 'qstreams_v2_32_resume_d7'])
def test_child_inherits_effective_d8_budget(module):
    with patch('subprocess.Popen') as p:
        ChildProxy().Popen(['python', '-m', module, '_worker', 'task.json'])
    assert p.call_args.args[0][2] == 'qstreams_v2_32_resume_d8'


def fixture(root, monkeypatch):
    line = {'job_results': {}, 'metadata_files': {}, 'pilot_jobs': {}, 'qualification_jobs': {}}
    ex = {}; prior = {}; results = {}
    def job(name, args, result):
        path = root/'jobs'/(name+'.result.json')
        atomic_json(path, {'source': r.BASE, 'status': 'complete', 'arguments': args, 'result': result})
        line['job_results'][path.name] = r.sha(path)
    for c in CONDITIONS:
        rt = asdict(RuntimeConfig(micro_batch=16, compiled=c.key not in ('L32_HC','L32_MHC','L32_F_G_bal')))
        ex[c.key] = {'runtime': rt}; line['pilot_jobs'][c.key] = {}
        for lr in LEARNING_RATES:
            prefix = {'L32_HC':'d5-', 'L32_MHC':'d7-', 'L32_F_G_bal':'d4-'}.get(c.key, '')
            name = prefix+'pilot-'+c.key+'-'+pilot_key(lr)
            directory = prefix+'pilots/'+c.key+'/'+pilot_key(lr)
            result = {'status': 'complete', 'nonfinite_events': 0, 'branch_opening_passed': True,
                      'initial_dev': {'ce': 10.}, 'final_dev': {'ce': 5-lr*1000}}
            job(name, {'condition': c.key, 'lr': lr, 'tokens': PILOT_TOKENS,
                       'runtime': rt, 'run_directory': directory}, result)
            line['pilot_jobs'][c.key][pilot_key(lr)] = name; results[c.key, lr] = result
            atomic_json(root/directory/'final.sha256.json', {'sha256': c.key+str(lr)})
        if c.key not in POLICY['inherited_qualifications']: continue
        path = directory+'/final.pt'; line['qualification_jobs'][c.key] = {}
        state = 'failed' if c.key in ('L32_F_G_bal','L32_HC','L32_MHC') else 'passed'
        p = {'lr': .001, 'runtime': rt, 'checkpoint': path, 'checkpoint_sha256': c.key+str(.001),
             'performance': {'job_wall_seconds': 5.}, 'overhead': {'job_wall_seconds': 11.},
             'backend': {}, 'inference_backends': {}, 'audit_status': state}
        prior[c.key] = p
        for kind in ('validation', 'audit', 'performance', 'overhead'):
            name = 'old-selected-'+kind+'-'+c.key
            result = {'validation': {'backend': {}, 'inference_backends': {}, 'job_wall_seconds': 2.},
                'audit': {'numerical_status': state, 'job_wall_seconds': 7.},
                'performance': p['performance'], 'overhead': p['overhead']}[kind]
            job(name, {'condition': c.key, 'checkpoint': path, 'runtime': rt}, result)
            line['qualification_jobs'][c.key][kind] = name
    for name, value in [('execution-selection', ex), ('learning-rate-selection', select_learning_rates(results)),
                        ('qualification-progress', {'conditions': prior})]:
        path = root/'development-d7'/(name+'.json'); atomic_json(path, value)
        line['metadata_files'][path.relative_to(root).as_posix()] = r.sha(path)
    atomic_json(root/'lineage-d8.json', line); atomic_json(root/'authorization-d8.json', {})
    monkeypatch.setattr(d, 'authorization', lambda root: ({'resume_source': 'fixture'}, {}))
    monkeypatch.setattr('qstreams_v2_32.stages.preflight', lambda root: {})
    monkeypatch.setattr(d, 'identity', lambda root: {'source': r.BASE})
    monkeypatch.setattr(d, 'stage', lambda *args: nullcontext())
    monkeypatch.setattr(d, 'quote', lambda *args: {'sha256': 'fixture'})
    class Ledger:
        def __init__(self, *a): pass
        def check(self): pass
        def affordability(self, seconds): assert seconds >= 7200
    monkeypatch.setattr(d, 'Ledger', Ledger)
    return line


def test_resume_runs_exactly_six_qualifications_without_new_pilots(tmp_path, monkeypatch):
    line = fixture(tmp_path, monkeypatch); calls = []
    def run(root, name, args, **kw):
        require_mode(args['mode']); calls.append((name, args))
        return {'seconds': 1., 'backend': {}, 'inference_backends': {}, 'numerical_status': 'passed',
                'mean_step_seconds': .2, 'job_wall_seconds': 10.}
    monkeypatch.setattr(d, 'run_job', run); d.develop(tmp_path)
    result = read_json(tmp_path/'development/result.json')
    assert len(calls) == 24 and len(result['conditions']) == 13
    assert result['inherited_qualifications'] == POLICY['inherited_qualifications']
    assert {a['condition'] for _, a in calls} == set(POLICY['remaining_qualifications'])
    assert result['conditions']['L32_MHC']['audit_status'] == 'failed'
    assert not result['conditions']['L32_MHC']['runtime']['compiled']
    d.verify_lineage(tmp_path, line)
    assert not read_json(tmp_path/'development-d8/quote-completeness.json')['quote_complete']
    assert not any((tmp_path/n).exists() for n in ('formal-approval.json','formal-ledger.json','freeze.json','resume-anchor-d8.json'))


def test_new_hard_failure_stops_once_without_fallback(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch); calls = []
    def run(*args, **kw):
        calls.append(args); raise JobFailure({'kind': 'correctness', 'error': 'fixed hard failure'})
    monkeypatch.setattr(d, 'run_job', run)
    with pytest.raises(JobFailure): d.develop(tmp_path)
    assert len(calls) == 1 and not (tmp_path/'development/result.json').exists()


def test_budget_admission_runs_before_any_gpu_work(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    class Ledger:
        def __init__(self,*a): pass
        def check(self): pass
        def affordability(self,*a): raise Deadline('budget')
    monkeypatch.setattr(d, 'Ledger', Ledger)
    monkeypatch.setattr(d, 'run_job', lambda *a, **k: pytest.fail('GPU work must not start'))
    with pytest.raises(Deadline): d.develop(tmp_path)


def test_tampered_old_receipt_is_not_reused(tmp_path, monkeypatch):
    line = fixture(tmp_path, monkeypatch); name = next(iter(line['job_results']))
    atomic_json(tmp_path/'jobs'/name, {})
    with pytest.raises(RuntimeError, match='Preserved job changed'): d.restore(tmp_path, line)


def test_selected_hash_mismatch_does_not_repeat_completed_work(tmp_path, monkeypatch):
    line = fixture(tmp_path, monkeypatch)
    p = read_json(tmp_path/'development-d7/qualification-progress.json')['conditions']['L32_MHC']
    atomic_json((tmp_path/p['checkpoint']).with_suffix('.sha256.json'), {'sha256': 'wrong'})
    with pytest.raises(RuntimeError, match='refusing to replay'): d.restore(tmp_path, line)
