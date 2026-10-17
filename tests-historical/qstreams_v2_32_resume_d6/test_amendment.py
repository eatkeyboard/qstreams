from copy import deepcopy
from dataclasses import asdict
import importlib.util
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from qstreams_v2_32.config import protocol, ModelConfig, RuntimeConfig, TrainConfig, CONDITIONS
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.numerical_helpers import gradient_errors
from qstreams_v2_32.artifacts import atomic_json, read_json
from qstreams_v2_32_resume_d6.policy import POLICY, execution_limits, reclassify
from qstreams_v2_32_resume_d6.entry import ChildProxy
from qstreams_v2_32_resume_d6 import development as d
from qstreams_v2_32_resume_d6.impact import vector_comparison, collected_gradients, fresh_update, probe_ce


def test_only_execution_two_constants_change():
    p=protocol();before=deepcopy(p);limits=execution_limits(p['audits']['gpu_bf16'])
    changed={k for k in limits if limits[k]!=p['audits']['gpu_bf16'][k]}
    assert changed=={'gradient_relative','gradient_absolute_sqrt_n'}
    assert p==before and limits['gradient_global_relative_l2']==.025
    assert not POLICY['fp64_full7_change'] and not POLICY['formal_authorized']
    assert POLICY['additional_excluded_hours']==0


@pytest.mark.parametrize('ratio,accepted',[(1.1822828195310573,True),(1.76884089945,True),(1.5249966016430716,True),(2.01,False)])
def test_original_and_doubled_criteria_coexist(ratio,accepted):
    norm=.002;delta=ratio*(.06*norm+1e-6*3**.5)
    original={'parameters':{'controller':{'elements':3,'reference_norm':norm,'delta_norm':delta,'bound_ratio':ratio}},
              'whole_model_relative_l2':.006,'passed':False}
    before=deepcopy(original);result=reclassify(original)
    assert result['passed']==accepted and result['maximum_bound_ratio']==pytest.approx(ratio/2)
    assert original==before and not original['passed']


def test_global_gate_is_not_doubled():
    original={'parameters':{'large':{'elements':1,'reference_norm':1.,'delta_norm':.03,'bound_ratio':.5}},
              'whole_model_relative_l2':.03,'passed':False}
    assert not reclassify(original)['passed']


@pytest.mark.parametrize('variant',['HC','MHC','F_G_bal'])
def test_amended_validation_keeps_original_metric_and_causality(variant,monkeypatch):
    from qstreams_v2_32_resume_d6 import validation
    torch.set_num_threads(1);torch.manual_seed(19)
    model=Decoder(ModelConfig.tiny(),variant,19,RuntimeConfig(precision='fp32',micro_batch=2,compiled=False))
    original={n:p.detach().clone() for n,p in model.named_parameters()}
    monkeypatch.setattr(validation,'backend_receipt',lambda *args:{'cpu_fixture':True})
    x=torch.randint(0,41,(2,8));y=torch.randint(0,41,(2,8))
    result=validation.execution_check(model,x,y)
    assert result['passed'] and result['original_execution_gradient_passed']
    assert result['gradients_vs_eager']['whole_model_relative_l2']==0
    assert all(row['causality_exact'] and row['repeat_exact'] for row in result['inference'])
    for n,p in model.named_parameters():assert torch.equal(p,original[n])


@pytest.mark.parametrize('variant',['HC','MHC','F_G_bal'])
def test_one_update_and_raw_small_metrics_are_recomputable(variant):
    torch.set_num_threads(1);torch.manual_seed(19)
    rt=RuntimeConfig(precision='fp32',micro_batch=2,compiled=False)
    model=Decoder(ModelConfig.tiny(),variant,19,rt)
    original={n:p.detach().clone() for n,p in model.named_parameters()}
    x=torch.randint(0,41,(4,8));y=torch.randint(0,41,(4,8))
    first,ce=collected_gradients(model,x,y,lambda:None)
    direct=Decoder(ModelConfig.tiny(),variant,19,rt);direct.load_state_dict(original)
    direct.loss(x,y).loss.backward()
    for n,p in direct.named_parameters():torch.testing.assert_close(first[n],p.grad,atol=1e-5,rtol=1e-4)
    config=TrainConfig(variant=variant,lr=.001)
    updates,norm=fresh_update(model,original,config)
    same,norm2=fresh_update(direct,original,config)
    report=vector_comparison(updates,same)
    assert norm>=0 and norm2>=0 and torch.isfinite(torch.tensor(ce))
    assert report['whole_relative_l2']<1e-3
    for n,p in model.named_parameters():
        torch.testing.assert_close(updates[n],p.detach().double()-original[n].double(),atol=0,rtol=0)
        if updates[n].numel()<=32:
            assert len(report['parameters'][n]['actual'])==updates[n].numel()


@pytest.mark.parametrize('module',['qstreams_v2_32','qstreams_v2_32_logging','qstreams_v2_32_resume_d4','qstreams_v2_32_resume_d5'])
def test_children_receive_d6_not_old_queue(module):
    with patch('subprocess.Popen') as mocked:ChildProxy().Popen(['python','-m',module,'_worker','fixture'])
    assert mocked.call_args.args[0][2]=='qstreams_v2_32_resume_d6'


def old_fixture():
    import qstreams_v2_32_resume_d5
    path=Path(qstreams_v2_32_resume_d5.__file__).resolve().parents[2]/'tests/qstreams_v2_32_resume_d5/test_recovery_d5.py'
    spec=importlib.util.spec_from_file_location('d5_fixture',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def configure_fixture(root,monkeypatch):
    from contextlib import nullcontext
    module=old_fixture();line=module.fixture(root)
    # D5's actual sixth row is eager HC, so it must not be reused for compiled HC.
    prior=read_json(root/'development-d4/qualification-progress.json')
    prior['conditions']['L32_HC']={'lr':.001,'runtime':{'compiled':False},'checkpoint':'eager-HC','checkpoint_sha256':'old'}
    atomic_json(root/'development-d5/qualification-progress.json',prior)
    atomic_json(root/'development-d5/learning-rate-selection.json',read_json(root/'development-d4/learning-rate-selection.json'))
    atomic_json(root/'lineage-d6.json',line);atomic_json(root/'authorization-d6.json',{})
    monkeypatch.setattr(d,'authorization',lambda root:({'resume_source':'fixture'},{}))
    monkeypatch.setattr('qstreams_v2_32.stages.preflight',lambda root:{})
    monkeypatch.setattr(d,'identity',lambda root:{'source':d.BASE})
    monkeypatch.setattr(d,'stage',lambda *args:nullcontext())
    class Ledger:
        def __init__(self,*args):pass
        def check(self,*args):pass
        def affordability(self,*args):pass
    monkeypatch.setattr(d,'Ledger',Ledger)
    monkeypatch.setattr(d,'quote',lambda *args:{'sha256':'base','formal_status':'awaiting_depth'})
    return line


def test_no_pilot_rerun_exact_five_reuse_and_two_probes(tmp_path,monkeypatch):
    line=configure_fixture(tmp_path,monkeypatch);calls=[]
    def run(root,name,args,**kw):
        calls.append((name,args))
        assert args['mode']!='train'
        return {'seconds':1.,'backend':{},'inference_backends':{},'numerical_status':'failed' if args['condition']=='L32_HC' else 'passed',
                'mean_step_seconds':.2,'job_wall_seconds':10.,'execution_tolerance_policy':POLICY,'original_execution_gradient_passed':False}
    monkeypatch.setattr(d,'run_job',run);d.develop(tmp_path)
    final=read_json(tmp_path/'development/result.json')
    assert len(final['conditions'])==13 and len(final['inherited_qualifications'])==5
    assert len(calls)==2+8*4 and [a['condition'] for _,a in calls[:2]]==['L32_HC','L32_MHC']
    assert all(a['mode']=='d6-impact' for _,a in calls[:2])
    assert final['conditions']['L32_HC']['runtime']['compiled']
    assert final['conditions']['L32_F_G_bal']['audit_status']=='failed'
    assert final['conditions']['L32_F_G_bal']['checkpoint'].startswith('development-d4/')
    assert not read_json(tmp_path/'development-d6/quote-completeness.json')['quote_complete']
    for n,h in line['job_results'].items():assert d.sha(tmp_path/'jobs'/n)==h
    assert not any((tmp_path/n).exists() for n in ('formal-ledger.json','formal-approval.json','freeze.json'))


def test_extra_batch_failure_stops_without_fallback_or_repeat(tmp_path,monkeypatch):
    configure_fixture(tmp_path,monkeypatch);calls=[]
    def fail(root,name,args,**kw):
        calls.append(name);raise RuntimeError('fixed extra batch fails doubled gate')
    monkeypatch.setattr(d,'run_job',fail)
    with pytest.raises(RuntimeError,match='fixed extra'):d.develop(tmp_path)
    assert calls==['d6-impact-L32_HC'] and not (tmp_path/'development/result.json').exists()
