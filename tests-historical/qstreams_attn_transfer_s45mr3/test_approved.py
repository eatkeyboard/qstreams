import copy
from pathlib import Path
from contextlib import nullcontext
import json
import numpy as np
import pytest
import torch
from qstreams_attn_transfer_s45mr3 import runtime as r, control as c
from qstreams_attn_transfer_supplement_run import state as old
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import optimizer_for, train_step, rng_state
from qstreams_v2_32.data import BatchStream

class Data:
    split='train'; context=8; targets=80
    def __init__(self): self.tokens=np.random.default_rng(123).integers(0,41,81,dtype=np.uint16)
    def __len__(self): return 10
    def window(self,i): return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]

def identity(precision='fp64'):
    return r.make_identity('ATTNRES_FULL','baseline',ModelConfig(layers=16,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant='B',seed=2002,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision=precision,micro_batch=2,output_chunk=7),source='CPU-fixture',
        data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)

def eq(a,b):
    if isinstance(a,torch.Tensor): assert torch.equal(a,b)
    elif isinstance(a,np.ndarray): np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: eq(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b): eq(x,y)
    else: assert a==b

@pytest.mark.parametrize('precision',['fp64','bf16'])
def test_full_restore_and_original_next_updates(precision):
    i=identity(precision); saved=rng_state();m=r.build_model(i)
    base=old.build_model(r.previous.prior.original_identity(r.previous.proposal.inner_identity(r.previous.inner_identity(r.inner_identity(i)))))
    eq(saved,rng_state())
    with torch.no_grad():
        for j,read in enumerate(base.depth_reads): read.query.add_(torch.linspace(-.04,.07,16)*(j+1))
    m.load_state_dict(base.state_dict());t=TrainConfig(**i['train']);o=optimizer_for(m,t);oo=optimizer_for(base,t)
    s=BatchStream(Data(),2002,2)
    for step in range(2):
        x,y,_=s._read(step);eq(train_step(m,o,x,y,t,step),train_step(base,oo,x,y,t,step));s.consumed=step+1
        eq(m.state_dict(),base.state_dict());eq(o.state_dict(),oo.state_dict())
    state=copy.deepcopy(r.checkpoint(m,o,s,i,2,1));x,y,_=s._read(2);train_step(m,o,x,y,t,2)
    n=r.build_model(i);p=optimizer_for(n,t);ss=BatchStream(Data(),2002,2)
    r.restore(state,n,p,ss,i);assert ss.consumed==2
    x,y,_=ss._read(2);train_step(n,p,x,y,t,2);eq(m.state_dict(),n.state_dict());eq(o.state_dict(),p.state_dict())
    state['format']='at1-s45mr1-full-state-v1'
    with pytest.raises(RuntimeError): r.restore(state,n,p,ss,i)

@pytest.mark.parametrize('precision',['fp64','bf16','fp32'])
@pytest.mark.parametrize('micro',[1,2])
def test_private_audit_copy_binds_all_segments(precision,micro):
    m=r.build_model(identity('bf16'));saved=rng_state();other=r.private_copy(m,precision=precision,micro=micro)
    eq(saved,rng_state());assert other.runtime.micro_batch==micro and other.runtime.precision==precision
    assert other._s45mr3_allocator==r.policy() and other._s45mr2_adapter==r.previous.policy() and other._s45mr2_execution==r.previous.proposal.policy()
    assert all(hasattr(layer.ffns['0'],'_mr2_original_forward') for layer in other.layers)
    assert hasattr(other,'_mr2_original_attention')
    base=r.previous.catalog.construct(other.config,'ATTNRES_FULL','baseline',other.seed,other.runtime,4)
    base.load_state_dict(other.state_dict());x,y,_=BatchStream(Data(),2002,2)._read(0)
    a,b=other.loss(x,y).loss,base.loss(x,y).loss;eq(a,b);a.backward();b.backward()
    eq({n:p.grad for n,p in other.named_parameters()},{n:p.grad for n,p in base.named_parameters()})
    assert all(p.grad is None for p in m.parameters())

def test_gpu_cannot_construct_without_validated_approval(monkeypatch):
    monkeypatch.setenv(r.ENV_KEYS[0],r.CONFIG)
    r.APPROVED.set(None)
    with pytest.raises(RuntimeError,match='validated MR3 approval'): r.build_model(identity(),'cuda')

def test_identity_rejects_omitted_adapter():
    i=identity();del i['execution_allocator'];i['sha256']=r.base_id.digest({k:v for k,v in i.items() if k!='sha256'})
    with pytest.raises(RuntimeError): r.inner_identity(i)

def test_candidate_scope_before_any_file_or_gpu():
    for i in list(range(7))+list(range(8,15)):
        with pytest.raises(RuntimeError,match='Only one'): c.candidate(Path('unused'),Path('unused'),'unused',Path('unused'),i)

def test_three_way_reuse_inventory():
    a={'old_root':'old','MR1_root':'mr1'}
    for i,job in enumerate(c.qualification_plan()['jobs']):
        p=c.previous.candidate_folder(Path('new'),a,i,job)
        assert p.parts[0]==('new' if i==7 else 'mr1' if i==4 else 'old')

def test_failed_update_and_declared_cap_telemetry(monkeypatch,tmp_path):
    ctx=c.AllocatorContext(tmp_path)
    monkeypatch.setattr(c.previous.old,'train_step',lambda *a: None)
    ctx.train(None,None,None,None,None,3)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    for n,v in [('max_memory_allocated',29*2**30),('max_memory_reserved',30*2**30),('memory_allocated',27*2**30),('memory_reserved',30*2**30)]:
        monkeypatch.setattr(torch.cuda,n,lambda v=v:v)
    try: raise torch.cuda.OutOfMemoryError('declared cap fixture')
    except torch.cuda.OutOfMemoryError:
        ctx.write(tmp_path/'result.json',{'status':'oom'},exclusive=True)
    v=json.loads((tmp_path/'result.json').read_text())['failure_context']
    assert v['completed_training_step']==4 and v['attempted_training_step']==4 and v['successful_train_calls']==1
    assert v['peak_allocated_bytes']==29*2**30 and v['peak_reserved_bytes']==30*2**30
    assert 'declared cap fixture' in v['traceback']
    def fail(*args): raise RuntimeError('fixture')
    monkeypatch.setattr(c.previous.old,'train_step',fail)
    with pytest.raises(RuntimeError): ctx.train(None,None,None,None,None,4)
    assert ctx.completed_training_step==4 and ctx.attempted_training_step==5

@pytest.mark.parametrize('pass_candidate',[True,False])
def test_one_candidate_then_all_missing_costs_or_stop(monkeypatch,tmp_path,pass_candidate):
    from datetime import datetime,timezone
    class Guard:
        start=datetime.now(timezone.utc)
        def check(self): pass
    monkeypatch.setattr(c,'guard',lambda *a:Guard())
    monkeypatch.setattr(c,'writer',lambda *a:nullcontext())
    auth=tmp_path/'auth.json';auth.write_text('{}');calls=[]
    rows=[{'job_key':str(i)} for i in range(15)]
    def effective(*a):
        if not pass_candidate: raise RuntimeError('not all qualified')
        return rows
    monkeypatch.setattr(c,'effective',effective)
    def worker(action,root,a,h,b,i,g):
        calls.append((action,i))
        if action=='full-dev': c.write_json(root/'full-dev'/str(i)/'cost.json',{'seconds':1},exclusive=True)
    monkeypatch.setattr(c,'_worker',worker)
    if pass_candidate:
        value=c.control(tmp_path,auth,'sha',Path('binding'))
        assert calls==[('candidate',7)]+[('full-dev',i) for i in range(15)]
        assert value['automatic_train45_authorized'] is False
    else:
        with pytest.raises(RuntimeError): c.control(tmp_path,auth,'sha',Path('binding'))
        assert calls==[('candidate',7)] and (tmp_path/'controller-stop.json').exists()
    with pytest.raises(FileExistsError): c.control(tmp_path,auth,'sha',Path('binding'))

def test_guard_rejects_unapproved_before_gpu(tmp_path):
    auth=tmp_path/'auth.json';auth.write_text('{"approved":false}')
    with pytest.raises(RuntimeError): c.guard(tmp_path,auth,c.file_sha(auth))
    assert r.APPROVED.get() is None
