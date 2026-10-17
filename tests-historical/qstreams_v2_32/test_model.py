from dataclasses import replace
import copy
import torch
import pytest
from qstreams_v2_32.config import *
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.controllers import rms

@pytest.mark.parametrize('condition',CONDITIONS,ids=lambda c:c.key)
def test_exact_parameter_counts(condition):
    c=condition.model_config()
    with torch.device('meta'): model=Decoder(c,condition.variant,runtime=RuntimeConfig(precision='fp32'))
    assert sum(p.numel() for p in model.parameters())==c.parameters(condition.variant)
    if model.spec.family=='role':
        assert not model.layers[-1].side_outputs and not model.layers[-1].broadcast_gates
        assert tuple(model.layers[-1].ffns)==('0',)
    assert sum(c.ffn_widths(condition.variant,0))==(1408 if condition.variant=='B_FULL' else 1024)

@pytest.mark.parametrize('variant',GROUPS)
@pytest.mark.parametrize('precision',['fp64','fp32'])
def test_nonzero_updated_causal_cache(variant,precision):
    torch.manual_seed(37);c=ModelConfig.tiny();rt=RuntimeConfig(precision=precision,micro_batch=1)
    m=Decoder(c,variant,19,rt);opt=torch.optim.AdamW(m.parameters(),lr=.001)
    x=torch.randint(c.vocab,(2,c.context));y=torch.randint(c.vocab,x.shape)
    for _ in range(2):
        opt.zero_grad();m.loss(x,y).loss.backward();opt.step()
    m.eval();tol={'atol':1e-9,'rtol':1e-7} if precision=='fp64' else {'atol':1e-5,'rtol':1e-4}
    with torch.no_grad():
        full=m(x,return_logits=True).logits
        future=x.clone();future[:,4:]=(future[:,4:]+7)%c.vocab
        assert torch.equal(full[:,:4],m(future,return_logits=True).logits[:,:4])
        for parts in ([1]*8,[1,3,4]):
            cache=None;offset=0;pieces=[]
            for count in parts:
                snapshots=None if cache is None else [(l.main.key.clone(),l.main.value.clone()) for l in cache.layers]
                out=m(x[:,offset:offset+count],cache=cache,use_cache=True,return_logits=True)
                if snapshots:
                    for before,old,new in zip(snapshots,cache.layers,out.cache.layers):
                        assert torch.equal(old.main.key,before[0]) and torch.equal(old.main.value,before[1])
                        assert torch.equal(new.main.key[...,:offset,:],before[0])
                        assert torch.equal(new.main.value[...,:offset,:],before[1])
                cache=out.cache;offset+=count;pieces.append(out.logits)
            torch.testing.assert_close(torch.cat(pieces,1),full,**tol)
            assert cache.nbytes==2*c.layers*2*c.heads*c.context*(c.width//c.heads)*cache.layers[0].main.key.element_size()

def test_gated_initial_function_and_backbone_gradient():
    c=ModelConfig.tiny();rt=RuntimeConfig(precision='fp64')
    a=Decoder(c,'F_B_bal',19,rt);b=Decoder(c,'F_G_bal',19,rt)
    x=torch.arange(16).reshape(2,8)%c.vocab;y=(x+1)%c.vocab
    assert torch.equal(a(x).hidden,b(x).hidden)
    a.loss(x,y).loss.backward();b.loss(x,y).loss.backward()
    other=dict(b.named_parameters())
    for name,p in a.named_parameters():
        assert torch.equal(p,other[name]);torch.testing.assert_close(p.grad,other[name].grad,atol=1e-9,rtol=1e-7)
    for layer in b.layers[:-1]:
        assert all(g.weight.grad.norm()>0 and g.bias.grad.norm()>0 for g in layer.broadcast_gates)
    b.gate_mode='zero';ind=Decoder(c,'F_I_bal',19,rt)
    assert torch.equal(b(x).hidden,ind(x).hidden)
    b.gate_mode='one';assert torch.equal(a(x).hidden,b(x).hidden)

def test_merged_read_and_parallel_broadcast():
    c=ModelConfig.tiny();m=Decoder(c,'F_B_merge',19,RuntimeConfig(precision='fp64'))
    torch.manual_seed(31);h=torch.randn(2,8,4,c.width,dtype=torch.float64);layer=m.layers[0]
    after,kv,tr=m._role_layer(layer,h,torch.arange(8),None,0,True)
    z=layer.attention_norm(h[...,1:,:].mean(-2))
    for i,key in enumerate(('q','k','v')):
        expected=torch.nn.functional.linear(z,layer.qkv.weight[i*c.width:(i+1)*c.width]).reshape(2,8,c.heads,-1).transpose(1,2)
        assert torch.equal(tr[key],expected)
    a=tr['streams_after_attention'];fs=[layer.ffns[str(i)](layer.ffn_norm(a[...,i,:])) for i in range(4)]
    expected=a+torch.stack([fs[0],*[fs[i]+fs[0] for i in range(1,4)]],-2)
    assert torch.equal(after,expected)

@pytest.mark.parametrize('last',[False,True])
@pytest.mark.parametrize('precision',['fp64','fp32'])
def test_mudd_literal_forward_backward_and_optimizer(last,precision):
    from qstreams_v2_32.controllers import MUDDAggregator
    dtype=torch.float64 if precision=='fp64' else torch.float32
    tol=dict(atol=1e-9,rtol=1e-7) if precision=='fp64' else dict(atol=1e-5,rtol=1e-4)
    torch.manual_seed(12);a=MUDDAggregator(16,2,last,1e-6).to(dtype=dtype)
    for p in a.parameters(): p.data.normal_(0,.1)
    b=copy.deepcopy(a)
    x=torch.randn(2,4,16,dtype=dtype,requires_grad=True);xx=x.detach().clone().requires_grad_()
    hs=[torch.randn_like(x,requires_grad=True) for _ in range(2)];hh=[h.detach().clone().requires_grad_() for h in hs]
    y,hist,_=a(x,hs)
    def norm(v,mod): return v/(v.square().mean(-1,keepdim=True)+mod.eps).sqrt()*mod.weight
    u=torch.nn.functional.gelu(norm(xx,b.controller_norm)@b.up.weight.T,approximate='tanh')
    ways=1 if last else 4
    weights=(u@b.down.weight.T).reshape(2,4,ways,3)+b.static
    histories=[*hh,norm(xx,b.history_norm)]
    pieces=[]
    for role in range(ways):
        z=sum(weights[...,role,j,None]*h for j,h in enumerate(histories))
        pieces.append(xx+(norm(z,b.post_norm) if last or role==3 else z))
    reference=pieces[0] if last else torch.stack(pieces,-2)
    torch.testing.assert_close(y,reference,**tol)
    (y.square().mean()+sum(h.square().mean() for h in hist)).backward()
    (reference.square().mean()+sum(h.square().mean() for h in histories)).backward()
    torch.testing.assert_close(x.grad,xx.grad,**tol)
    for pa,pb in zip(a.parameters(),b.parameters()): torch.testing.assert_close(pa.grad,pb.grad,**tol)
    oa=torch.optim.AdamW(a.parameters(),lr=.001);ob=torch.optim.AdamW(b.parameters(),lr=.001);oa.step();ob.step()
    for pa,pb in zip(a.parameters(),b.parameters()): torch.testing.assert_close(pa,pb,**tol)

def test_mudd_initial_equivalence_and_gradient_opening():
    c=ModelConfig.tiny();r=RuntimeConfig(precision='fp64');a=Decoder(c,'B',19,r);b=Decoder(c,'MUDD',19,r)
    x=torch.arange(16).reshape(2,8)%c.vocab;y=(x+1)%c.vocab
    assert torch.equal(a(x).hidden,b(x).hidden)
    b.loss(x,y).loss.backward()
    for l in b.layers:
        assert l.mudd.down.weight.grad.norm()>0 and l.mudd.static.grad.norm()>0
        assert l.mudd.up.weight.grad.norm()==0
    o=torch.optim.AdamW(b.parameters(),lr=.001);o.step();o.zero_grad();b.loss(x,y).loss.backward()
    assert all(l.mudd.up.weight.grad.norm()>0 for l in b.layers)

def test_chunked_head_and_accumulation():
    c=ModelConfig.tiny();x=torch.arange(32).reshape(4,8)%c.vocab;y=(x+1)%c.vocab
    a=Decoder(c,'F_G_bal',19,RuntimeConfig(precision='fp64',output_chunk=3))
    b=Decoder(c,'F_G_bal',19,RuntimeConfig(precision='fp64',output_chunk=2048))
    a.train();b.train();loss=a.loss(x,y).loss;loss.backward()
    for start in range(4): (b.loss(x[start:start+1],y[start:start+1]).loss/4).backward()
    for pa,pb in zip(a.parameters(),b.parameters()): torch.testing.assert_close(pa.grad,pb.grad,atol=1e-9,rtol=1e-7)
    expected=torch.nn.functional.cross_entropy(a(x,return_logits=True).logits.flatten(0,1),y.flatten())
    torch.testing.assert_close(loss,expected,atol=1e-9,rtol=1e-7)

def test_registry_and_schedule():
    assert len(CONDITIONS)==13 and len(formal_order())==39
    assert {r['seed'] for r in formal_order()}==set(SEEDS)
    assert TrainConfig().steps==30517 and TrainConfig().actual_tokens==999981056
    assert math.ceil(TrainConfig().steps*.05)==1526
    assert TrainConfig(nominal_tokens=PILOT_TOKENS).steps==1525
    assert ModelConfig().parameters('F_G_bal')-ModelConfig().parameters('F_B_bal')==23901
