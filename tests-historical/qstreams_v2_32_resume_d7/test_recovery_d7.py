from copy import deepcopy
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from qstreams_v2_32.artifacts import atomic_json,read_json
from qstreams_v2_32.config import CONDITIONS,LEARNING_RATES,ModelConfig,RuntimeConfig,TrainConfig
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import optimizer_for
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32_resume_d7 import development as d,observation
from qstreams_v2_32_resume_d7.policy import POLICY,runtime_decision
from qstreams_v2_32_resume_d7.impact import parameter_copy,update,optimizer_fingerprint,collected_gradients,vector_comparison
from qstreams_v2_32_resume_d7.entry import DeadlineProcess,ChildProxy


def completed_impact():
    return {'status':'complete','static_checks':[{'batch_index':i,'validation':{'passed':True}} for i in range(3)],
        'paired_steps':[{'step':i} for i in range(1,33)],
        'dev_comparisons':[{'step':i,'mean_signed_difference':.00001,'mean_absolute_difference':.00002} for i in (0,1,8,16,32)],
        'final_cumulative_updates':{'whole_relative_l2':.001}}


def test_observation_cannot_waive_failed_execution_gate():
    r=completed_impact();r['static_checks'][1]['validation']['passed']=False
    assert not runtime_decision(r)['compiled_supported']
    assert runtime_decision(r)['reason']=='unchanged_D6_execution_gate_failed'
    assert POLICY['additional_excluded_hours']==0 and not POLICY['formal_authorized']


@pytest.mark.parametrize('change',['partial','high_mean','high_mae','update','timeout'])
def test_bounded_runtime_flags_are_conservative(change):
    r=completed_impact()
    if change=='partial':r['paired_steps'].pop()
    elif change=='high_mean':r['dev_comparisons'][-1]['mean_signed_difference']=.001
    elif change=='high_mae':r['dev_comparisons'][-1]['mean_absolute_difference']=.001
    elif change=='update':r['final_cumulative_updates']['whole_relative_l2']=.03
    else:r={'status':'incomplete'}
    assert not runtime_decision(r)['compiled_supported']


def test_supported_short_diagnostic_is_not_long_run_verdict():
    r=runtime_decision(completed_impact())
    assert r['compiled_supported'] and not r['long_run_harmlessness_established']


def test_finite_gradient_exceedance_does_not_block_measurement(monkeypatch):
    torch.set_num_threads(1)
    m=Decoder(ModelConfig.tiny(),'MHC',19,RuntimeConfig(precision='fp32',micro_batch=2))
    before=parameter_copy(m);original=observation.gradient_errors
    def finite_failed(*args):
        r=original(*args);p=next(iter(r['parameters'].values()))
        p['delta_norm']=.5;p['bound_ratio']=10.;r['maximum_bound_ratio']=10.;r['passed']=False
        return r
    monkeypatch.setattr(observation,'gradient_errors',finite_failed)
    monkeypatch.setattr(observation,'backend_receipt',lambda *args:{'fixture':True})
    x=torch.randint(0,41,(2,8));y=torch.randint(0,41,(2,8))
    r=observation.execution_observation(m,x,y)
    assert r['observation_complete'] and not r['passed']
    assert all(v['causality_exact'] and v['repeat_exact'] for v in r['inference'])
    assert all(torch.equal(p,before[n]) for n,p in m.named_parameters())


def test_nonfinite_remains_hard(monkeypatch):
    torch.set_num_threads(1)
    m=Decoder(ModelConfig.tiny(),'MHC',19,RuntimeConfig(precision='fp32',micro_batch=2))
    with torch.no_grad():m.embedding.weight.fill_(float('nan'))
    with pytest.raises(FloatingPointError):
        observation.execution_observation(m,torch.zeros((2,8),dtype=torch.long),torch.ones((2,8),dtype=torch.long))


def test_nonzero_common_adam_state_is_independent_and_updates_match():
    torch.set_num_threads(1);rt=RuntimeConfig(precision='fp32',micro_batch=2)
    a=Decoder(ModelConfig.tiny(),'MHC',19,rt); opt=optimizer_for(a,TrainConfig(variant='MHC',lr=.001))
    x=torch.randint(0,41,(4,8));y=torch.randint(0,41,(4,8))
    for _ in range(2):
        before=parameter_copy(a);collected_gradients(a,x,y,lambda:None);update(a,opt,before)
    b=Decoder(ModelConfig.tiny(),'MHC',19,rt);b.load_state_dict(a.state_dict())
    other=optimizer_for(b,TrainConfig(variant='MHC',lr=.001));other.load_state_dict(deepcopy(opt.state_dict()))
    assert optimizer_fingerprint(other)==optimizer_fingerprint(opt)
    for s,t in zip(opt.state.values(),other.state.values()):
        assert s['exp_avg'].data_ptr()!=t['exp_avg'].data_ptr()
    common=parameter_copy(a)
    collected_gradients(a,x,y,lambda:None);ua,_=update(a,opt,common)
    collected_gradients(b,x,y,lambda:None);ub,_=update(b,other,common)
    assert vector_comparison(ua,ub)['whole_delta_norm']==0


def test_parent_deadline_covers_unresponsive_worker(tmp_path,monkeypatch):
    class Process:
        pid=123;returncode=None
        def poll(self):return self.returncode
        def kill(self):self.returncode=-9
        def wait(self):self.returncode=-9;return -9
    import qstreams_v2_32_resume_d7.entry as entry
    clock=[0.];monkeypatch.setattr(entry.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(entry.os,'killpg',lambda *args:None,raising=False)
    p=Process();output=tmp_path/'result.json'
    bounded=DeadlineProcess(p,{'output':str(output),'source':'fixture','arguments':{'mode':'d7-impact'}},3600)
    clock[0]=3599;assert bounded.poll() is None
    clock[0]=3600;assert bounded.poll()==-9
    assert read_json(output)['kind']=='diagnostic_timeout'


@pytest.mark.parametrize('module',['qstreams_v2_32','qstreams_v2_32_logging','qstreams_v2_32_resume_d4','qstreams_v2_32_resume_d5','qstreams_v2_32_resume_d6'])
def test_children_use_d7(module):
    with patch('subprocess.Popen') as p:ChildProxy().Popen(['python','-m',module,'_worker','no-fixture-file'])
    assert p.call_args.args[0][2]=='qstreams_v2_32_resume_d7'


def fixture(root,monkeypatch):
    import qstreams_v2_32_resume_d5
    file=Path(qstreams_v2_32_resume_d5.__file__).resolve().parents[2]/'tests/qstreams_v2_32_resume_d5/test_recovery_d5.py'
    spec=importlib.util.spec_from_file_location('d5_test_fixture',file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    line=m.fixture(root);executions=read_json(root/'development-d4/execution-selection.json')
    prior=read_json(root/'development-d4/qualification-progress.json')['conditions']
    def save_job(name,args,result):
        p=root/'jobs'/(name+'.result.json');atomic_json(p,{'status':'complete','source':d.inherited.__globals__['BASE'],'arguments':args,'result':result})
        line['job_results'][p.name]=d.sha(p)
    for key,jobs in line['qualification_jobs'].items():
        for kind,name in jobs.items():
            row=read_json(root/'jobs'/(name+'.result.json'));row['result']['job_wall_seconds']=10.
            save_job(name,row['arguments'],row['result'])
            if kind in ('performance','overhead'):prior[key][kind]=row['result']
    key='L32_HC';rt={**executions[key]['runtime'],'compiled':False};executions[key]['runtime']=rt
    for lr in LEARNING_RATES:
        lrkey='lr-'+format(lr,'.0e');old=line['pilot_jobs'][key][lrkey]
        row=read_json(root/'jobs'/(old+'.result.json'));row['arguments']['runtime']=rt
        row['arguments']['run_directory']='development-d5/pilots/'+key+'/'+lrkey
        name='d5-pilot-'+key+'-'+lrkey;save_job(name,row['arguments'],row['result']);line['pilot_jobs'][key][lrkey]=name
        atomic_json(root/row['arguments']['run_directory']/'final.sha256.json',{'sha256':'eagerHC'+str(lr)})
    path='development-d5/pilots/L32_HC/lr-1e-03/final.pt'
    prior[key]={'lr':.001,'runtime':rt,'checkpoint':path,'checkpoint_sha256':'eagerHC0.001',
        'performance':{'job_wall_seconds':10.},'overhead':{'job_wall_seconds':10.},'backend':{},'inference_backends':{},'audit_status':'failed'}
    line['qualification_jobs'][key]={}
    for kind in ('validation','audit','performance','overhead'):
        name='d5-selected-'+kind+'-'+key;line['qualification_jobs'][key][kind]=name
        result={'job_wall_seconds':10.,'backend':{},'inference_backends':{}} if kind=='validation' else {'job_wall_seconds':10.,'numerical_status':'failed'} if kind=='audit' else prior[key][kind]
        save_job(name,{'condition':key,'runtime':rt,'checkpoint':path},result)
    eager={**executions['L32_MHC'],'runtime':{**executions['L32_MHC']['runtime'],'compiled':False}}
    save_job('refine-L32_MHC-0',{},eager);save_job('screen-L32_MHC-0-m16',{}, {**eager,'validation':{'passed':True}})
    atomic_json(root/'development-d5/execution-selection.json',executions)
    atomic_json(root/'development-d5/qualification-progress.json',{'conditions':prior})
    atomic_json(root/'development-d5/learning-rate-selection.json',read_json(root/'development-d4/learning-rate-selection.json'))
    line['execution_selection_sha256']=d.sha(root/'development-d5/execution-selection.json')
    atomic_json(root/'lineage-d7.json',line);atomic_json(root/'authorization-d7.json',{})
    monkeypatch.setattr(d,'authorization',lambda root:({'resume_source':'fixture'},{}))
    monkeypatch.setattr('qstreams_v2_32.stages.preflight',lambda root:{})
    monkeypatch.setattr(d,'identity',lambda root:{'source':'fixture'})
    monkeypatch.setattr(d,'stage',lambda *args:nullcontext())
    class Ledger:
        def __init__(self,*args):pass
        def check(self):pass
        def affordability(self,*args):pass
    monkeypatch.setattr(d,'Ledger',Ledger);monkeypatch.setattr(d,'quote',lambda *args:{'sha256':'fixture','formal_status':'awaiting_depth'})
    return line


@pytest.mark.parametrize('mode',['supported','exceeded','timeout'])
def test_recovery_reuses_six_and_only_mhc_can_rerun_lr(tmp_path,monkeypatch,mode):
    line=fixture(tmp_path,monkeypatch);calls=[]
    def run(root,name,args,**kw):
        calls.append((name,args))
        if args['mode']=='d7-impact':
            if mode=='timeout':raise JobFailure({'kind':'diagnostic_timeout','error':'fixed cap'})
            row=completed_impact()
            if mode=='exceeded':row['static_checks'][1]['validation']['passed']=False
            return row
        if args['mode']=='train':
            assert args['condition']=='L32_MHC' and not args['runtime']['compiled']
            atomic_json(root/args['run_directory']/'final.sha256.json',{'sha256':'new'+str(args['lr'])})
            return {'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                    'initial_dev':{'ce':10.,'seconds':1.},'final_dev':{'ce':5-args['lr']*1000,'seconds':1.}}
        return {'seconds':1.,'backend':{},'inference_backends':{},'numerical_status':'passed',
            'mean_step_seconds':.2,'job_wall_seconds':10.,'original_execution_gradient_passed':True}
    monkeypatch.setattr(d,'run_job',run);d.develop(tmp_path)
    final=read_json(tmp_path/'development/result.json')
    assert len(final['conditions'])==13 and len(final['inherited_qualifications'])==6
    assert not final['conditions']['L32_HC']['runtime']['compiled']
    assert final['conditions']['L32_HC']['audit_status']=='failed'
    assert final['conditions']['L32_MHC']['runtime']['compiled']==(mode=='supported')
    assert len([a for _,a in calls if a['mode']=='train'])==(0 if mode=='supported' else 3)
    assert len(calls)==1+7*4+(0 if mode=='supported' else 3)
    for n,h in line['job_results'].items():assert d.sha(tmp_path/'jobs'/n)==h
    assert not read_json(tmp_path/'development-d7/quote-completeness.json')['quote_complete']
    assert not any((tmp_path/n).exists() for n in ('formal-ledger.json','formal-approval.json','freeze.json'))


def test_hard_diagnostic_failure_stops_without_fallback(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);calls=[]
    def run(root,name,args,**kw):
        calls.append(name);raise JobFailure({'kind':'nonfinite','error':'hard failure'})
    monkeypatch.setattr(d,'run_job',run)
    with pytest.raises(JobFailure):d.develop(tmp_path)
    assert len(calls)==1 and not (tmp_path/'development/result.json').exists()
