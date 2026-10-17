"""Loop/matrix literal references are independent from production controller helpers."""
import copy
import pytest
import torch
from torch.nn import functional as F
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.config import ModelConfig,RuntimeConfig

def literal(c,h,family):
    n,d=h.shape[-2:]
    if family=='HC':
        z=(h-h.mean(-1,keepdim=True))/torch.sqrt(h.var(-1,unbiased=False,keepdim=True)+c.norm.eps)
        z=z*c.norm.weight+c.norm.bias
        alpha=c.static_alpha+c.alpha_scale*torch.tanh(torch.einsum('...id,dj->...ij',z,c.alpha_projection))
        beta=c.static_beta+c.beta_scale*torch.tanh((z*c.beta_projection).sum(-1))
        read=sum(alpha[...,i,0,None]*h[...,i,:] for i in range(n))
        res=torch.stack([sum(alpha[...,i,j+1,None]*h[...,i,:] for i in range(n)) for j in range(n)],-2)
        return read,res,beta
    if family=='MHC':
        flat=h.flatten(-2);z=flat/torch.sqrt(flat.square().mean(-1,keepdim=True)+c.eps)
        z=torch.einsum('...d,df->...f',z,c.dynamic_projection)
        pre=torch.sigmoid(z[...,:n]*c.scales[0]+c.bias[:n])
        post=2*torch.sigmoid(z[...,n:2*n]*c.scales[1]+c.bias[n:2*n])
        p=(z[...,2*n:]*c.scales[2]+c.bias[2*n:]).reshape(*h.shape[:-2],n,n).exp()
        for _ in range(20):
            p=p/p.sum(-2,keepdim=True)
            p=p/p.sum(-1,keepdim=True)
        read=sum(pre[...,i,None]*h[...,i,:] for i in range(n))
        res=torch.stack([sum(p[...,i,j,None]*h[...,j,:] for j in range(n)) for i in range(n)],-2)
        return read,res,post
    z=torch.stack([h[...,i,:]/torch.sqrt(h[...,i,:].square().mean(-1,keepdim=True)+c.eps)*c.norm_gain[i] for i in range(n)],-2)
    flat=z.flatten(-2)
    gate=F.linear(F.silu(F.linear(flat,c.read_down.weight)/n),c.read_up.weight).sigmoid().reshape_as(h)
    read=sum(gate[...,i,:]*z[...,i,:] for i in range(n))/n
    write=2*F.linear(flat,c.write.weight).div(n).sigmoid()
    return read,h,write

@pytest.mark.parametrize('family',['HC','MHC','GR'])
@pytest.mark.parametrize('precision',['fp64','fp32'])
def test_literal_controller_forward_and_backward(family,precision):
    m=Decoder(ModelConfig.tiny(),family,19,RuntimeConfig(precision=precision))
    c=m.layers[0].controllers[0]
    with torch.no_grad():
        for p in c.parameters():p.add_(torch.randn_like(p)*.13)
    d=copy.deepcopy(c);dtype=torch.float64 if precision=='fp64' else torch.float32
    x=torch.randn(2,3,4,16,dtype=dtype,requires_grad=True);y=x.detach().clone().requires_grad_()
    a=c(x)[:3];b=literal(d,y,family);tol=dict(atol=1e-9,rtol=1e-7) if precision=='fp64' else dict(atol=1e-5,rtol=1e-4)
    for p,q in zip(a,b):torch.testing.assert_close(p,q,**tol)
    weights=[torch.randn_like(p) for p in a]
    sum((p*w).sum() for p,w in zip(a,weights)).backward()
    sum((p*w).sum() for p,w in zip(b,weights)).backward()
    torch.testing.assert_close(x.grad,y.grad,**tol)
    for p,q in zip(c.parameters(),d.parameters()):torch.testing.assert_close(p.grad,q.grad,**tol)
    oa=torch.optim.AdamW(c.parameters(),lr=1e-3,betas=(.9,.95),eps=1e-8)
    ob=torch.optim.AdamW(d.parameters(),lr=1e-3,betas=(.9,.95),eps=1e-8)
    oa.step();ob.step()
    for p,q in zip(c.parameters(),d.parameters()):torch.testing.assert_close(p,q,**tol)
    if family=='MHC':
        assert c.iterations==20
        mix=c(x)[3]['mix'];torch.testing.assert_close(mix.sum(-1),torch.ones_like(mix[...,0]),**tol)
    if family=='GR':
        assert isinstance(m.layers[0].attention_norm,torch.nn.Identity)
        assert isinstance(m.layers[0].ffn_norm,torch.nn.Identity)

def test_hc_static_direction_and_cyclic_read():
    m=Decoder(ModelConfig.tiny(),'HC',19,RuntimeConfig(precision='fp64'))
    h=torch.randn(2,3,4,16,dtype=torch.float64)
    for index,c in enumerate(c for l in m.layers for c in l.controllers):
        read,res,write,_=c(h)
        assert torch.equal(read,h[...,index%4,:]) and torch.equal(res,h)
        assert torch.equal(write,torch.ones_like(write))
