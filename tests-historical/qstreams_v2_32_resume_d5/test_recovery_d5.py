from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime,timedelta
from pathlib import Path
from unittest.mock import patch
import pytest
from qstreams_v2_32.artifacts import atomic_json,read_json
from qstreams_v2_32.config import CONDITIONS,LEARNING_RATES,RuntimeConfig,PILOT_TOKENS
from qstreams_v2_32.workflow import pilot_key
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32_resume_d5 import development as d,resource as r
from qstreams_v2_32_resume_d5.entry import ChildProxy

def test_exclusion_is_additive_and_post_resume_idle_counts():
    stop=datetime.fromisoformat(r.STOP);resume=stop+timedelta(hours=4)
    prior={'allocation_hours':36,'used_hours':26.,'excluded_hours':23.58475465777778,
           'physical_used_hours':49.58475465777778,'d4_excluded_hours':19.59873157361111}
    now=resume+timedelta(hours=1)
    a=r.reconcile(prior,resume.isoformat(),now)
    assert a['used_hours']==22 and a['remaining_hours']==14
    assert a['physical_used_hours']==prior['physical_used_hours'] and a['d4_excluded_hours']==prior['d4_excluded_hours']
    assert a['d5_excluded_hours']==4 and a['excluded_hours']==prior['excluded_hours']+4
    b=r.reconcile({**prior,'used_hours':27},resume.isoformat(),now+timedelta(hours=1))
    assert b['used_hours']==23 and b['remaining_hours']==13 and not b['clock_reset']

@pytest.mark.parametrize('hours',[-1,0,3])
def test_invalid_exclusion_rejected(hours):
    stop=datetime.fromisoformat(r.STOP)
    with pytest.raises(RuntimeError):r.reconcile({'allocation_hours':36,'used_hours':22},
        (stop+timedelta(hours=hours)).isoformat(),stop+timedelta(hours=2))

@pytest.mark.parametrize('module',['qstreams_v2_32','qstreams_v2_32_logging','qstreams_v2_32_resume_d4'])
def test_child_always_inherits_d5(module):
    with patch('subprocess.Popen') as p:ChildProxy().Popen(['python','-m',module,'_worker','fixture'])
    assert p.call_args.args[0][2]=='qstreams_v2_32_resume_d5'

def fixture(root):
    line={'job_results':{},'metadata_files':{},'pilot_jobs':{},'qualification_jobs':{}}
    execution={};prior={};selection={'selected':{c.key:.001 for c in CONDITIONS}}
    def job(name,args,result,status='complete',kind=None):
        p=root/'jobs'/f'{name}.result.json'
        atomic_json(p,{'source':r.BASE,'status':status,'kind':kind,'arguments':args,'result':result})
        line['job_results'][p.name]=r.sha(p)
    for i,c in enumerate(CONDITIONS):
        rt=asdict(RuntimeConfig(micro_batch=16,compiled=c.key!='L32_F_G_bal'))
        execution[c.key]={'runtime':rt,'budget_step_seconds':.4,'backend':{},'peak_allocated_bytes':100}
        line['pilot_jobs'][c.key]={}
        for lr in LEARNING_RATES:
            prefix='d4-' if c.key=='L32_F_G_bal' else ''
            folder='development-d4' if prefix else 'development'
            directory=f'{folder}/pilots/{c.key}/{pilot_key(lr)}'
            name=f'{prefix}pilot-{c.key}-{pilot_key(lr)}';line['pilot_jobs'][c.key][pilot_key(lr)]=name
            args={'condition':c.key,'runtime':rt,'lr':lr,'tokens':PILOT_TOKENS,'run_directory':directory}
            result={'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                    'initial_dev':{'ce':10.,'seconds':1.},'final_dev':{'ce':5-lr*1000,'seconds':1.}}
            job(name,args,result);atomic_json(root/directory/'final.sha256.json',{'sha256':c.key+str(lr)})
        if i<5:
            folder='development-d4' if c.key=='L32_F_G_bal' else 'development'
            path=f'{folder}/pilots/{c.key}/{pilot_key(.001)}/final.pt'
            prior[c.key]={'lr':.001,'runtime':rt,'checkpoint':path,'checkpoint_sha256':c.key+str(.001),
                'performance':{'fixture':'performance'},'overhead':{'fixture':'overhead'},'backend':{},
                'inference_backends':{},'audit_status':'failed' if c.key=='L32_F_G_bal' else 'passed'}
            line['qualification_jobs'][c.key]={}
            for kind in ('validation','audit','performance','overhead'):
                prefix='d4-' if c.key=='L32_F_G_bal' else ''
                name=f'{prefix}selected-{kind}-{c.key}';line['qualification_jobs'][c.key][kind]=name
                result={'performance':prior[c.key]['performance'],'overhead':prior[c.key]['overhead'],
                        'validation':{'backend':{},'inference_backends':{}},
                        'audit':{'numerical_status':prior[c.key]['audit_status']}}[kind]
                job(name,{'condition':c.key,'runtime':rt,'checkpoint':path},result)
    eager={**execution[d.FALLBACK],'runtime':{**execution[d.FALLBACK]['runtime'],'compiled':False}}
    job('refine-'+d.FALLBACK+'-0',{},eager)
    job('screen-'+d.FALLBACK+'-0-m16',{}, {**eager,'validation':{'passed':True}})
    job('d4-selected-validation-'+d.FALLBACK,{'condition':d.FALLBACK,'runtime':execution[d.FALLBACK]['runtime']},{},'failed','correctness')
    for name,value in [('execution-selection',execution),('learning-rate-selection',selection),('qualification-progress',{'conditions':prior})]:
        p=root/'development-d4'/f'{name}.json';atomic_json(p,value);line['metadata_files'][p.relative_to(root).as_posix()]=r.sha(p)
    line['execution_selection_sha256']=line['metadata_files']['development-d4/execution-selection.json']
    atomic_json(root/'lineage-d5.json',line);atomic_json(root/'authorization-d5.json',{})
    return line

def mocks(root,monkeypatch,mode):
    line=fixture(root);calls=[]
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
            assert args['condition']==d.FALLBACK and not args['runtime']['compiled']
            if mode=='hard':raise JobFailure({'kind':'correctness','error':'new eager error'})
            if mode=='nonfinite' and args['lr']==.001:raise JobFailure({'kind':'nonfinite','error':'fixed-grid exclusion'})
            atomic_json(root/args['run_directory']/'final.sha256.json',{'sha256':'new'+str(args['lr'])})
            score=(0. if args['lr']==.0006 else 9.) if mode=='changed' else 5-args['lr']*1000
            return {'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                    'initial_dev':{'ce':10.,'seconds':1.},'final_dev':{'ce':score,'seconds':1.}}
        return {'seconds':1.,'backend':{},'inference_backends':{},'numerical_status':'failed' if args['condition']==d.FALLBACK else 'passed',
                'mean_step_seconds':.2,'job_wall_seconds':10.,'wall_seconds':10.}
    monkeypatch.setattr(d,'run_job',run)
    monkeypatch.setattr(d,'quote',lambda root,result:{'formal_status':'awaiting_depth','sha256':'fixture'})
    return line,calls

@pytest.mark.parametrize('mode',['unchanged','changed','nonfinite'])
def test_exact_reuse_and_only_three_hc_pilots(tmp_path,monkeypatch,mode):
    line,calls=mocks(tmp_path,monkeypatch,mode);d.develop(tmp_path)
    final=read_json(tmp_path/'development/result.json');selected=final['learning_rates']['selected']
    assert len(final['conditions'])==13 and len(final['inherited_qualifications'])==5
    assert selected[d.FALLBACK]==(.001 if mode=='unchanged' else .0006)
    assert all(selected[c.key]==.001 for c in CONDITIONS if c.key!=d.FALLBACK)
    assert [a['lr'] for _,a in calls if a['mode']=='train']==list(LEARNING_RATES)
    assert len(calls)==3+8*4
    assert all(n.startswith('d5-') for n,_ in calls)
    assert final['conditions']['L32_F_G_bal']['checkpoint'].startswith('development-d4/')
    assert final['conditions']['L32_F_G_bal']['audit_status']=='failed'
    assert final['conditions'][d.FALLBACK]['audit_status']=='failed'
    assert not final['conditions'][d.FALLBACK]['runtime']['compiled']
    for n,h in line['job_results'].items():assert r.sha(tmp_path/'jobs'/n)==h
    assert not any((tmp_path/n).exists() for n in ('formal-ledger.json','formal-approval.json','freeze.json'))

def test_new_hard_error_stops_without_retry(tmp_path,monkeypatch):
    _,calls=mocks(tmp_path,monkeypatch,'hard')
    with pytest.raises(JobFailure,match='eager error'):d.develop(tmp_path)
    assert len(calls)==1 and not (tmp_path/'development/result.json').exists()

def test_changed_old_job_is_not_reused(tmp_path):
    line=fixture(tmp_path);name='d4-pilot-L32_F_G_bal-'+pilot_key(.001)
    atomic_json(tmp_path/'jobs'/(name+'.result.json'),{})
    with pytest.raises(RuntimeError,match='changed'):d.inherited(tmp_path,name,line)

@pytest.mark.parametrize('field,value',[('lr',.0006),('runtime',{'compiled':False}),('checkpoint','b'),('checkpoint_sha256','other')])
def test_mismatch_prevents_qualification_reuse(field,value):
    row={'lr':.001,'runtime':{'compiled':True},'checkpoint':'a','checkpoint_sha256':'sha'}
    changed={**row,field:value}
    assert not d.can_reuse_qualification(changed,.001,{'compiled':True},'a','sha')

@pytest.mark.parametrize('command',['approve-formal','freeze','train','evaluate'])
def test_original_formal_denial_still_applies(tmp_path,monkeypatch,command):
    from qstreams_v2_32 import continuation,cli
    atomic_json(tmp_path/'authorization-d3.json',{})
    monkeypatch.setattr(continuation,'authorization',lambda root:{'formal_authorized':False})
    args=['--root',str(tmp_path),command]
    if command=='approve-formal':args+=['--hours','300','--authorization','test-only-unapproved']
    with pytest.raises(PermissionError,match='development-only'):cli.main(args)
    assert not any((tmp_path/n).exists() for n in ('formal-ledger.json','formal-approval.json','freeze.json'))
