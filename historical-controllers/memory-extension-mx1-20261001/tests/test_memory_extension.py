import ast,copy,inspect
from pathlib import Path
import numpy as np
import pytest
import torch
import at1_memory_extension_mx1 as mx
import memory_policy_mx1 as policy
from qstreams_attn_transfer_run.plan import LIMITS,qualification_plan,common_runtime

def authority():
    return dict(schema='at1-memory-extension-mx1',approved=True,human_authorization='raise ceiling and continue',
        original_source=mx.cx.SCIENCE,original_plan=mx.cx.PLAN,original_clock_sha256=mx.cx.CLOCK,data_binding_sha256=mx.cx.DATA,
        cx1_authorization_sha256=mx.CX1_AUTH,allocated_bytes=policy.ALLOCATED,reserved_bytes=policy.RESERVED,
        total_cap_hours=15,candidate_watchdog_seconds=600,full_dev_watchdog_seconds=2400,
        permitted_new_candidate=mx.TARGET,candidate_attempts=1,uniform_policy_all_33=True,
        numerical_limits_unchanged=True,original_failure_preserved=True,clock_reset=False,idle_exclusions=False,
        F1_hours_transferred=0,production_training_authorized=False,automatic_retry=False)

def test_scope():mx.validate_authority(authority())

@pytest.mark.parametrize('key,value',[
    ('approved',False),('human_authorization',''),('allocated_bytes',30*2**30),('reserved_bytes',31*2**30),
    ('total_cap_hours',16),('candidate_attempts',2),('permitted_new_candidate','HC-base-m32'),
    ('candidate_watchdog_seconds',900),('full_dev_watchdog_seconds',3000),('uniform_policy_all_33',False),
    ('numerical_limits_unchanged',False),('original_failure_preserved',False),('clock_reset',True),
    ('idle_exclusions',True),('F1_hours_transferred',1),('production_training_authorized',True),('automatic_retry',True),
    ('original_source','wrong'),('original_plan','wrong'),('original_clock_sha256','wrong'),('data_binding_sha256','wrong'),('cx1_authorization_sha256','wrong')])
def test_unapproved_change_refused(key,value):
    a=authority();a[key]=value
    with pytest.raises(RuntimeError):mx.validate_authority(a)

def test_limit_changes_exactly_resources():
    updated=policy.limits(LIMITS)
    assert {k:(LIMITS[k],updated[k]) for k in LIMITS if LIMITS[k]!=updated[k]}=={
        'allocated_bytes':(26*2**30,28*2**30),'reserved_bytes':(28*2**30,30*2**30)}

@pytest.mark.parametrize('key',list(policy.NUMERIC))
def test_numerical_mutation_refused(key):
    old={**LIMITS,key:LIMITS[key]*2}
    with pytest.raises(RuntimeError):policy.limits(old)

@pytest.mark.parametrize('kind',['cache','training'])
def test_AST_only_resource_constants_and_error_message_change(kind):
    from qstreams_v2_32.runtime import cached_logits
    from qstreams_attn_transfer_run.training import _run
    source=inspect.getsource(cached_logits if kind=='cache' else _run)
    old=ast.parse(source);new=policy.resource_ast(source,kind)
    for n in ast.walk(new):
        if isinstance(n,ast.Compare) and isinstance(n.left,ast.Call) and isinstance(n.left.func,ast.Attribute):
            if n.left.func.attr=='max_memory_allocated':assert n.comparators[0].left.value==28;n.comparators[0].left.value=26
            if n.left.func.attr=='max_memory_reserved':assert n.comparators[0].left.value==30;n.comparators[0].left.value=28
        if isinstance(n,ast.Constant) and isinstance(n.value,str):n.value=n.value.replace('MX1 28 GiB allocated cap','26 GiB allocated cap')
    assert ast.dump(new)==ast.dump(old)

def test_unknown_AST_refused():
    with pytest.raises(RuntimeError):policy.resource_ast('def f():pass','cache')

def rows():
    old=[{**j,'status':'passed','seconds_per_step_repeats':[1.,1.1,1.2] if j['micro_batch']==32 else [2.,2.1,2.2]} for j in qualification_plan()['jobs']]
    new=copy.deepcopy(next(r for r in old if r['job_key']==mx.TARGET))
    for r in old:
        if r['job_key']==mx.TARGET:r.update(status='oom',error='V2 cache audit exceeded 26 GiB allocated cap');r.pop('seconds_per_step_repeats')
    memory=dict(peak_allocated_bytes=int(26.1*2**30),peak_reserved_bytes=int(26.4*2**30),no_sampling_or_timing_hooks=True)
    return old,new,memory

def test_supplement_and_selection_leave_old_rows_intact():
    old,new,memory=rows();snapshot=copy.deepcopy(old)
    effective=mx.effective_rows(old,new,memory)
    assert common_runtime(effective)==32 and old==snapshot
    assert sum(r['status']=='oom' for r in old)==1
    assert sum(r['status']=='passed' for r in effective)==66

@pytest.mark.parametrize('mutation',['missing','duplicate','other_failure','new_failure','new_identity','allocated','reserved','sampled'])
def test_qualification_rejects_incomplete_or_unqualified(mutation):
    old,new,memory=rows()
    if mutation=='missing':old.pop()
    elif mutation=='duplicate':old[-1]=copy.deepcopy(old[0])
    elif mutation=='other_failure':old[0]['status']='finite_numerical_failure'
    elif mutation=='new_failure':new['status']='finite_numerical_failure'
    elif mutation=='new_identity':new['mode']='base'
    elif mutation=='allocated':memory['peak_allocated_bytes']=policy.ALLOCATED
    elif mutation=='reserved':memory['peak_reserved_bytes']=policy.RESERVED
    else:memory['no_sampling_or_timing_hooks']=False
    with pytest.raises(RuntimeError):mx.effective_rows(old,new,memory)

def test_previously_attempted_job_is_not_restarted(tmp_path):
    (tmp_path/'candidate-process').mkdir()
    with pytest.raises(FileExistsError):mx.run_child(tmp_path,None,'candidate',None,None)

class Dataset:
    def __init__(self,split='train'):
        self.split,self.context,self.targets=split,8,80
        self.tokens=np.random.default_rng(98).integers(0,41,81,dtype=np.uint16)
    def __len__(self):return 10
    def window(self,i):return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]

def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b

@pytest.mark.parametrize('family',['HC','MHC','GR'])
def test_patched_training_same_state_and_exact_resume(family,tmp_path):
    from qstreams_attn_transfer_run.identity import make_identity
    from qstreams_attn_transfer_run.training import run_training
    from qstreams_attn_transfer_run.storage import load_checkpoint
    from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig
    from qstreams_v2_32.training import configure_numerics
    configure_numerics(71,'cpu')
    ident=make_identity(family,'qkv_ffn_lora',ModelConfig.tiny(),
        TrainConfig(variant=family,seed=1001,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision='fp64',micro_batch=2,output_chunk=7),source='cpu-fixture',
        data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)
    fn=policy.training_function()
    run_training(tmp_path/'old',ident,Dataset(),Dataset('dev'),diagnostic_windows=2)
    fn(tmp_path/'new',ident,Dataset(),Dataset('dev'),diagnostic_windows=2)
    with pytest.raises(KeyboardInterrupt):fn(tmp_path/'resumed',ident,Dataset(),Dataset('dev'),diagnostic_windows=2,fixture_interrupt_after=2)
    fn(tmp_path/'resumed',ident,Dataset(),Dataset('dev'),diagnostic_windows=2,resume=True)
    states=[load_checkpoint(tmp_path/n/'final.pt') for n in ('old','new','resumed')]
    for key in ('model','optimizer','rng','data','scheduler','opening','diagnostics_done'):
        equal(states[0][key],states[1][key]);equal(states[1][key],states[2][key])
    with pytest.raises(RuntimeError):fn(tmp_path/'forbidden',ident,Dataset(),Dataset('dev'),device='cuda')
