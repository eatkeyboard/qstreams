import ast
import copy
import inspect
import numpy as np
import pytest
import torch
from qstreams_attn_transfer_s45mr1 import runtime as r
from qstreams_attn_transfer_s45mr1 import control as ctl
from qstreams_attn_transfer_supplement_run import catalog, identity as bi, state as bs, numerical as bn
from qstreams_attn_transfer_r2.model import DepthRead
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import optimizer_for, train_step, rng_state
from qstreams_v2_32.data import BatchStream
from qstreams_v2_32.runtime import cached_logits as original_cache

class Data:
    def __init__(self, split='train'):
        self.split,self.context,self.targets=split,8,80
        self.tokens=np.random.default_rng(98).integers(0,41,81,dtype=np.uint16)
    def __len__(self): return 10
    def window(self,i): return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]

def ident(family='ATTNRES_FULL', mode='baseline', precision='fp64', seed=1001, layers=4):
    return r.make_identity(family,mode,ModelConfig(layers=layers,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant=catalog.core_variant(family),seed=seed,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision=precision,micro_batch=2,output_chunk=7),source='cpu-synthetic',
        data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)

def equal(a,b):
    if isinstance(a,torch.Tensor): assert torch.equal(a,b)
    elif isinstance(a,np.ndarray): np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b): equal(x,y)
    else: assert a==b

@pytest.mark.parametrize('precision',['fp64','bf16'])
@pytest.mark.parametrize('seed',[1001,2002,3003])
def test_perturbed_full_model_exact_forward_gradient_optimizer(precision,seed):
    i=ident(precision=precision,seed=seed); before=rng_state()
    m=r.build_model(i); old=bs.build_model(r.original_identity(i)); equal(before,rng_state())
    equal(m.state_dict(),old.state_dict())
    with torch.no_grad():
        for j,read in enumerate(old.depth_reads):
            read.query.copy_(torch.linspace(-.11,.12,16,dtype=read.query.dtype)*(j+1))
            read.key_norm.weight.copy_(torch.linspace(.8,1.2,16,dtype=read.query.dtype))
    m.load_state_dict(old.state_dict()); x,y,_=BatchStream(Data(),seed,2)._read(0)
    a,b=m.loss(x,y).loss,old.loss(x,y).loss
    assert torch.equal(a,b); a.backward();b.backward()
    equal({n:p.grad for n,p in m.named_parameters()},{n:p.grad for n,p in old.named_parameters()})
    t=TrainConfig(**i['train']);o=optimizer_for(m,t);p=optimizer_for(old,t)
    for step in range(3):
        equal(train_step(m,o,x,y,t,step),train_step(old,p,x,y,t,step))
        equal(m.state_dict(),old.state_dict());equal(o.state_dict(),p.state_dict())

def test_mutating_history_after_forward_cannot_change_recomputation():
    m=r.build_model(ident()); read=m.depth_reads[0]; original=copy.deepcopy(read)
    original.forward=DepthRead.forward.__get__(original,DepthRead)
    a=[torch.randn(2,8,16,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    b=[x.detach().clone().requires_grad_(True) for x in a]
    out,weights=read(a); expected,w=original(b)
    a.append(torch.full_like(a[0],1e9)); (out.square().sum()+weights.square().sum()).backward()
    (expected.square().sum()+w.square().sum()).backward()
    equal(out,expected);equal([x.grad for x in a[:3]],[x.grad for x in b])
    equal([p.grad for p in read.parameters()],[p.grad for p in original.parameters()])

def test_recomputation_runs_in_backward_but_not_no_grad(monkeypatch):
    m=r.build_model(ident());f=DepthRead.forward;calls=[]
    def observed(self,history): calls.append(len(history));return f(self,history)
    monkeypatch.setattr(DepthRead,'forward',observed)
    h=[torch.randn(2,8,16,dtype=torch.float64,requires_grad=True) for _ in range(4)]
    out,_=m.depth_reads[0](h);assert len(calls)==1;out.sum().backward();assert len(calls)==2
    with torch.no_grad():m.depth_reads[0](h)
    assert len(calls)==3

def test_saved_activation_bytes_drop_without_changing_values():
    i=ident(layers=16);m=r.build_model(i);o=bs.build_model(r.original_identity(i));x,y,_=BatchStream(Data(),1001,2)._read(0)
    def saved(model):
        sizes=[]
        with torch.autograd.graph.saved_tensors_hooks(lambda t:(sizes.append(t.numel()*t.element_size()) or t),lambda t:t):
            loss=model.loss(x,y).loss
        return loss, sum(sizes)
    a,an=saved(m);b,bn=saved(o);assert torch.equal(a,b);assert an < bn*.45

@pytest.mark.parametrize('precision',['bf16','fp64'])
@pytest.mark.parametrize('family,mode',[('GR','o_full_ffn_lora'),('ATTNRES_FULL','baseline')])
def test_full_state_next_update_exact(family,mode,precision):
    i=ident(family,mode,precision);m=r.build_model(i);t=TrainConfig(**i['train']);o=optimizer_for(m,t);s=BatchStream(Data(),1001,2)
    for step in range(2):
        x,y,_=s._read(step);train_step(m,o,x,y,t,step);s.consumed=step+1
    v=copy.deepcopy(r.checkpoint(m,o,s,i,2,3.2,diagnostics_done=[0,1]))
    x,y,_=s._read(2);train_step(m,o,x,y,t,2)
    n=r.build_model(i);p=optimizer_for(n,t);ss=BatchStream(Data(),1001,2)
    assert r.restore(v,n,p,ss,i)==(2,3.2);x,y,_=ss._read(2);train_step(n,p,x,y,t,2)
    equal(m.state_dict(),n.state_dict());equal(o.state_dict(),p.state_dict())

@pytest.mark.parametrize('change',['old','policy','source','format','rng','scheduler'])
def test_recovery_refuses_changed_identity_transactionally(change):
    i=ident();m=r.build_model(i);t=TrainConfig(**i['train']);o=optimizer_for(m,t);s=BatchStream(Data(),1001,2)
    v=copy.deepcopy(r.checkpoint(m,o,s,i,0,0));before=copy.deepcopy(m.state_dict());rng=rng_state()
    if change=='old':v=bs.checkpoint(m,o,s,r.original_identity(i),0,0)
    if change in ('policy','source'):
        key='depth_read_checkpoint' if change=='policy' else 'extension_source_sha256'
        v['identity']['execution_mr1'][key]='bad'
    if change=='format':v['format']='old'
    if change=='rng':v['rng'].pop('numpy')
    if change=='scheduler':v['scheduler']['next_lr']=100
    with pytest.raises((RuntimeError,KeyError)):r.restore(v,m,o,s,i)
    equal(m.state_dict(),before);equal(rng_state(),rng)

@pytest.mark.parametrize('family,mode',catalog.CONDITIONS)
def test_only_full_attnres_changes_grad_execution(family,mode):
    i=ident(family,mode);new=r.build_model(i);old=bs.build_model(r.original_identity(i));equal(new.state_dict(),old.state_dict())
    assert new._s45mr1_execution['depth_read_checkpoint']==(family=='ATTNRES_FULL')
    if family!='ATTNRES_FULL':assert type(new)==type(old) and new.forward.__func__==old.forward.__func__

@pytest.mark.parametrize('family,mode',[('ATTNRES_FULL','baseline'),('GR','o_full_ffn_lora')])
def test_private_copies_and_numerical_audit_preserve_policy(family,mode):
    m=r.build_model(ident(family,mode,'bf16')); before=copy.deepcopy(m.state_dict());rng=rng_state()
    for precision in ['bf16','fp32']:
        n=r.private_copy(m,precision=precision);assert n._s45mr1_execution==m._s45mr1_execution
    x,y,_=BatchStream(Data(),1001,2)._read(0);v=r.audit(m,(x.token_ids,y.token_ids),Data('dev'))
    assert v['limits']['ce']==.0005 and v['limits']['gradient_relative']==.12
    assert v['inference']['repeat_exact'] and v['inference']['causal_exact']
    equal(before,m.state_dict());equal(rng,rng_state())

@pytest.mark.parametrize('family,mode',[('ATTNRES_FULL','baseline'),('GR','o_full_ffn_lora')])
@pytest.mark.parametrize('parts',[[1]*8,[4,4]])
def test_cache_helper_parity(family,mode,parts):
    m=r.build_model(ident(family,mode,'bf16'));x=torch.arange(8)[None]
    a,ac=r.cached_logits(m,x,parts);b,bc=original_cache(m,x,parts);equal(a,b)
    assert ac.length==bc.length==8
    equal([(z.main.key,z.main.value) for z in ac.layers],[(z.main.key,z.main.value) for z in bc.layers])

def test_cache_helper_ast_only_resource_guards_change():
    def normalized(f):
        tree=ast.parse(inspect.getsource(f.__wrapped__))
        class Normalize(ast.NodeTransformer):
            def visit_Expr(self,node):
                if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):return None
                return self.generic_visit(node)
            def visit_If(self,node):
                if 'ids.is_cuda' in ast.unparse(node.test): return None
                return self.generic_visit(node)
            def visit_Constant(self,node):
                if isinstance(node.value,str):return ast.Constant(value='message')
                return node
        return ast.dump(Normalize().visit(tree),include_attributes=False)
    assert normalized(r.cached_logits)==normalized(original_cache)

@pytest.mark.parametrize('allocated,reserved,fail',[(26.2,26.4,False),(27.99,29.99,False),(28,29,True),(27,30,True)])
def test_cache_memory_policy(monkeypatch,allocated,reserved,fail):
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:int(allocated*2**30))
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:int(reserved*2**30))
    if fail:
        with pytest.raises(torch.cuda.OutOfMemoryError):r.memory_check()
    else:r.memory_check()

def test_same_numerical_and_candidate_bytecode():
    assert r.audit.__code__ is bn.audit.__code__
    assert r.inference_checks.__wrapped__.__code__ is bn._inference_checks.__wrapped__.__code__
    assert ctl._candidate.__code__ is ctl.old.run_candidate.__code__
    assert ctl.REPLACEMENTS==(4,7)
    jobs=ctl.qualification_plan()['jobs']
    assert [(jobs[x]['family'],jobs[x]['mode']) for x in ctl.REPLACEMENTS]==[('GR','o_full_ffn_lora'),('ATTNRES_FULL','baseline')]

def test_unauthorized_reexecution_rejected(tmp_path):
    for i in range(15):
        if i not in ctl.REPLACEMENTS:
            with pytest.raises(RuntimeError,match='Only the two'):
                ctl.candidate(tmp_path,tmp_path/'missing','bad',tmp_path/'missing',i)
    p=tmp_path/'auth.json';p.write_text('{}')
    with pytest.raises(RuntimeError,match='approval SHA'):ctl.guard(tmp_path,p,'bad')
