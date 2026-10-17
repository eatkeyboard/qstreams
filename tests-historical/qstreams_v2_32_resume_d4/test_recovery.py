from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,timezone,timedelta
import json,os
from pathlib import Path
from unittest.mock import patch
import pytest
from qstreams_v2_32.config import CONDITIONS,LEARNING_RATES,RuntimeConfig,PILOT_TOKENS
from qstreams_v2_32.artifacts import atomic_json,read_json
from qstreams_v2_32.workflow import pilot_key
from qstreams_v2_32_resume_d4 import development as d,resource as r
from qstreams_v2_32_resume_d4.entry import ChildProxy


def test_wait_exclusion_keeps_prior_spending_and_future_idle():
    stop=datetime.fromisoformat(r.STOP);resume=stop+timedelta(hours=19)
    old={'allocation_hours':36,'used_hours':41.,'excluded_hours':3.9860230841666664,'physical_used_hours':44.9860230841666664}
    result=r.reconcile(old,resume.isoformat(),resume+timedelta(hours=1))
    assert result['used_hours']==22 and result['remaining_hours']==14
    assert result['physical_used_hours']==old['physical_used_hours'] and result['d4_excluded_hours']==19
    later=r.reconcile({**old,'used_hours':42},resume.isoformat(),resume+timedelta(hours=2))
    assert later['used_hours']==23 and later['remaining_hours']==13
    assert later['d4_resume_started']==result['d4_resume_started'] and not later['clock_reset']


@pytest.mark.parametrize('offset',[-1,0,3])
def test_invalid_wait_interval_fails(offset):
    stop=datetime.fromisoformat(r.STOP)
    with pytest.raises(RuntimeError):r.reconcile({'allocation_hours':36,'used_hours':20},
                (stop+timedelta(hours=offset)).isoformat(),stop+timedelta(hours=2))


def test_qualification_reuse_requires_every_identity_field():
    row={'lr':.001,'runtime':{'compiled':True},'checkpoint':'a','checkpoint_sha256':'sha'}
    assert d.can_reuse_qualification(row,.001,{'compiled':True},'a','sha')
    for args in [(.0006,{'compiled':True},'a','sha'),(.001,{'compiled':False},'a','sha'),
                 (.001,{'compiled':True},'b','sha'),(.001,{'compiled':True},'a','changed')]:
        assert not d.can_reuse_qualification(row,*args)


def test_child_inherits_both_overlays():
    with patch('subprocess.Popen') as popen:ChildProxy().Popen(['python','-m','qstreams_v2_32','_worker','job'])
    assert popen.call_args.args[0][2]=='qstreams_v2_32_resume_d4'


def fixture(root):
    executions={};lineage={'job_results':{},'metadata_files':{}};selection={'selected':{c.key:.001 for c in CONDITIONS}};prior={}
    def job(name,args,result,status='complete',kind=None):
        p=root/'jobs'/f'{name}.result.json'
        atomic_json(p,{'source':r.BASE,'status':status,'kind':kind,'arguments':args,'result':result})
        lineage['job_results'][p.name]=r.sha(p)
    for i,c in enumerate(CONDITIONS):
        rt=asdict(RuntimeConfig(micro_batch=16,compiled=True))
        executions[c.key]={'runtime':rt,'budget_step_seconds':.3,'backend':{},'peak_allocated_bytes':100}
        for lr in LEARNING_RATES:
            directory=f'development/pilots/{c.key}/{pilot_key(lr)}'
            result={'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                    'initial_dev':{'ce':10.,'seconds':1.},'final_dev':{'ce':5-lr*1000,'seconds':1.}}
            job(f'pilot-{c.key}-{pilot_key(lr)}',{'runtime':rt,'lr':lr,'tokens':PILOT_TOKENS,'run_directory':directory},result)
            atomic_json(root/directory/'final.sha256.json',{'sha256':c.key+str(lr)})
        if i<4:
            prior[c.key]={'lr':.001,'runtime':rt,'checkpoint':f'development/pilots/{c.key}/{pilot_key(.001)}/final.pt',
                          'checkpoint_sha256':c.key+str(.001)}
            for kind in ('validation','audit','performance','overhead'):job(f'selected-{kind}-{c.key}',{}, {})
    eager={**executions[d.GATE],'runtime':{**executions[d.GATE]['runtime'],'compiled':False}}
    job('refine-'+d.GATE+'-0',{},eager)
    job('screen-'+d.GATE+'-0-m16',{}, {**eager,'validation':{'passed':True}})
    job('selected-validation-'+d.GATE,{'condition':d.GATE,'runtime':executions[d.GATE]['runtime']},{},'failed','correctness')
    for name,value in [('execution-selection',executions),('learning-rate-selection',selection),('qualification-progress',{'conditions':prior})]:
        p=root/'development'/f'{name}.json';atomic_json(p,value);lineage['metadata_files'][p.relative_to(root).as_posix()]=r.sha(p)
    lineage['execution_selection_sha256']=lineage['metadata_files']['development/execution-selection.json']
    atomic_json(root/'lineage-d4.json',lineage);atomic_json(root/'authorization-d4.json',{})
    return lineage


@pytest.mark.parametrize('change_lr',[False,True])
def test_complete_recovery_dispatch_reuses_exact_only_and_never_failed_job(tmp_path,monkeypatch,change_lr):
    lineage=fixture(tmp_path);calls=[]
    monkeypatch.setattr(d,'authorization',lambda root:({'resume_source':'fixture'},{}))
    monkeypatch.setattr('qstreams_v2_32.stages.preflight',lambda root:{})
    monkeypatch.setattr(d,'identity',lambda root:{'source':r.BASE})
    monkeypatch.setattr(d,'stage',lambda *args:nullcontext())
    class Ledger:
        def __init__(self,*args):pass
        def check(self,*args):pass
        def affordability(self,*args):pass
    monkeypatch.setattr(d,'Ledger',Ledger)
    def run(root,name,args,**kw):
        calls.append((name,args))
        if args['mode']=='train':
            assert args['condition']==d.GATE and not args['runtime']['compiled']
            atomic_json(root/args['run_directory']/'final.sha256.json',{'sha256':'new'+str(args['lr'])})
            score=(0. if args['lr']==.0006 else 9.) if change_lr else 5-args['lr']*1000
            return {'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                    'initial_dev':{'ce':10.,'seconds':1.},'final_dev':{'ce':score,'seconds':1.}}
        return {'seconds':1.,'backend':{},'inference_backends':{},'numerical_status':'passed',
                'mean_step_seconds':.2,'job_wall_seconds':10.,'wall_seconds':10.}
    monkeypatch.setattr(d,'run_job',run)
    monkeypatch.setattr(d,'quote',lambda root,result:{'formal_status':'awaiting_depth','sha256':'fixture'})
    result=d.develop(tmp_path)
    final=read_json(tmp_path/'development/result.json')
    assert len(final['conditions'])==13
    assert [args['lr'] for _,args in calls if args['mode']=='train']==list(LEARNING_RATES)
    assert not any(name=='selected-validation-'+d.GATE for name,_ in calls)
    assert len(calls)==3+4*(13 if change_lr else 9)
    assert len(final['inherited_qualifications'])==(0 if change_lr else 4)
    assert final['conditions'][d.GATE]['runtime']['compiled'] is False
    for name,h in lineage['job_results'].items():assert r.sha(tmp_path/'jobs'/name)==h
    assert not any((tmp_path/n).exists() for n in ('formal-ledger.json','formal-approval.json','freeze.json'))


def test_changed_old_receipt_not_reused(tmp_path):
    line=fixture(tmp_path);name='pilot-L32_B-'+pilot_key(.001)
    p=tmp_path/'jobs'/f'{name}.result.json';row=read_json(p);row['result']['final_dev']['ce']=0.;atomic_json(p,row)
    with pytest.raises(RuntimeError,match='changed'):d.inherited(tmp_path,name,line)
