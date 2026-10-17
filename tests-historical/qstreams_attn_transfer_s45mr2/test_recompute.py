import copy
import numpy as np
import pytest
import torch
from qstreams_attn_transfer_s45mr2 import runtime as r
from qstreams_attn_transfer_s45mr1 import runtime as mr1
from qstreams_attn_transfer_supplement_run import state as old
from qstreams_v2_32.config import ModelConfig,RuntimeConfig,TrainConfig
from qstreams_v2_32.training import optimizer_for,train_step,rng_state
from qstreams_v2_32.data import BatchStream

class Data:
    split='train';context=8;targets=80
    def __init__(self):self.tokens=np.random.default_rng(123).integers(0,41,81,dtype=np.uint16)
    def __len__(self):return 10
    def window(self,i):return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]
def identity(precision='fp64',seed=1001):
    return r.make_identity('ATTNRES_FULL','baseline',ModelConfig(layers=16,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant='B',seed=seed,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision=precision,micro_batch=2,output_chunk=7),source='CPU-proposal',
        data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)
def eq(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:eq(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):eq(x,y)
    else:assert a==b

@pytest.mark.parametrize('precision',['fp64','bf16'])
@pytest.mark.parametrize('seed',[1001,2002,3003])
def test_original_equations_gradients_and_updates(precision,seed):
    i=identity(precision,seed);rng=rng_state();new=r.build_model(i);base=old.build_model(mr1.original_identity(r.inner_identity(i)))
    eq(rng,rng_state());eq(new.state_dict(),base.state_dict())
    with torch.no_grad():
        for j,read in enumerate(base.depth_reads):
            read.query.add_(torch.linspace(-.12,.13,16,dtype=read.query.dtype)*(j+1))
            read.key_norm.weight.mul_(torch.linspace(.8,1.2,16,dtype=read.query.dtype))
    new.load_state_dict(base.state_dict());x,y,_=BatchStream(Data(),seed,2)._read(0)
    a,b=new.loss(x,y).loss,base.loss(x,y).loss;eq(a,b);a.backward();b.backward()
    eq({n:p.grad for n,p in new.named_parameters()},{n:p.grad for n,p in base.named_parameters()})
    t=TrainConfig(**i['train']);o=optimizer_for(new,t);p=optimizer_for(base,t)
    for step in range(2):
        eq(train_step(new,o,x,y,t,step),train_step(base,p,x,y,t,step));eq(new.state_dict(),base.state_dict());eq(o.state_dict(),p.state_dict())

@pytest.mark.parametrize('precision',['fp64','bf16'])
def test_next_update_restores_all_state(precision):
    i=identity(precision);m=r.build_model(i);t=TrainConfig(**i['train']);o=optimizer_for(m,t);s=BatchStream(Data(),1001,2)
    for step in range(2):
        x,y,_=s._read(step);train_step(m,o,x,y,t,step);s.consumed=step+1
    v=copy.deepcopy(r.checkpoint(m,o,s,i,2,1));x,y,_=s._read(2);train_step(m,o,x,y,t,2)
    n=r.build_model(i);p=optimizer_for(n,t);ss=BatchStream(Data(),1001,2);r.restore(v,n,p,ss,i)
    x,y,_=ss._read(2);train_step(n,p,x,y,t,2);eq(m.state_dict(),n.state_dict());eq(o.state_dict(),p.state_dict())
    del v['identity']['execution_mr2']
    with pytest.raises(RuntimeError):r.restore(v,n,p,ss,i)

@pytest.mark.parametrize('precision',['fp64','bf16'])
def test_no_grad_trace_and_full_cache_unchanged(precision):
    i=identity(precision);m=r.build_model(i);base=old.build_model(mr1.original_identity(r.inner_identity(i)))
    x=torch.arange(8)[None]
    with torch.no_grad():
        eq(m(x,return_logits=True).logits,base(x,return_logits=True).logits)
        eq(m(x,trace=True).traces,base(x,trace=True).traces)
        for parts in [[1]*8,[4,4]]:
            a,_=mr1.cached_logits(m,x,parts);b,_=mr1.cached_logits(base,x,parts);eq(a,b)

def test_gpu_proposal_refuses_dispatch():
    with pytest.raises(RuntimeError,match='no GPU authorization'):r.build_model(identity(),'cuda')

def test_saved_tensor_storage_below_depth_only():
    i=identity('bf16');m=r.build_model(i);depth=mr1.build_model(r.inner_identity(i));x,y,_=BatchStream(Data(),1001,2)._read(0)
    def size(model):
        storage={}
        def pack(t):
            s=t.untyped_storage();storage[s.data_ptr()]=s.nbytes();return t
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):loss=model.loss(x,y).loss
        return loss,sum(storage.values())
    a,sa=size(m);b,sb=size(depth);eq(a,b);assert sa<sb
