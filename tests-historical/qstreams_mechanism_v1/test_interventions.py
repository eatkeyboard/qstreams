import copy
import pytest
import torch
from torch.nn import functional as F
from qstreams_v2_32.config import ModelConfig,RuntimeConfig
from qstreams_v2_32.model import attend
from qstreams_v2_32.training import rng_state
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_mechanism_v1.interventions import (Intervention,SCOPES,evaluation_copy,
    match_rms,replace_reads,replace_outputs,UndefinedRMS,geometry,preserved_evaluation)
from qstreams_mechanism_v1.runner import same_tree,state_digest

torch.set_num_threads(1)

def model(family,mode,precision='fp64',layers=3):
    c=ModelConfig(layers=layers,width=16,heads=2,context=8,vocab=41)
    m=TransferDecoder(c,family,mode,19,RuntimeConfig(precision=precision))
    # Exercise learned, asymmetric behavior rather than only copied initialization.
    with torch.no_grad():
        for p in m.parameters():p.add_(torch.randn_like(p)*.03)
    return m

@pytest.mark.parametrize('family',('HC','MHC','GR'))
@pytest.mark.parametrize('mode',('qkv','merged','qkv_o'))
@pytest.mark.parametrize('precision',('fp64','fp32','bf16'))
def test_noop_exact_and_private_state_rng(family,mode,precision):
    m=model(family,mode,precision);m.layers[0].eval()
    flags=[x.training for x in m.modules()];before=state_digest(m)
    x=torch.tensor([[1,2,3,4,5]])
    rng=rng_state();a=evaluation_copy(m,Intervention())
    assert same_tree(rng,rng_state())
    with preserved_evaluation(m),preserved_evaluation(a):
        expected=m(x,return_logits=True,trace=True)
        actual=a(x,return_logits=True,trace=True)
    assert torch.equal(expected.logits,actual.logits)
    assert torch.equal(expected.hidden,actual.hidden)
    for s,t in zip(expected.traces,actual.traces):
        for name in ('streams_after','attention_updates','ffn_updates'):
            assert torch.equal(s[name],t[name])
    assert same_tree(rng,rng_state()) and state_digest(m)==before
    assert flags==[x.training for x in m.modules()]
    assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(m.parameters(),a.parameters()))

@pytest.mark.parametrize('scope,expected',(('early',range(1,6)),('middle',range(6,11)),('late',range(11,17)),('all',range(1,17))))
@pytest.mark.parametrize('kind,mode',(('read','qkv'),('write','qkv_o')))
def test_scopes_actual_16_layer_dispatch(scope,expected,kind,mode):
    m=evaluation_copy(model('HC',mode,layers=16),Intervention(kind,scope))
    with preserved_evaluation(m):m(torch.tensor([[1,2,3]]),return_logits=True)
    assert [r['layer'] for r in m.measurements if r['intervened']]==list(expected)

@pytest.mark.parametrize('mode',('qkv','merged'))
@pytest.mark.parametrize('matched',(False,True))
def test_read_formula_independent(mode,matched):
    x=torch.randn(2,5,3,16,dtype=torch.float64)
    shared=(x[:,:,0]+x[:,:,1]+x[:,:,2])/3
    orig=x if mode=='qkv' else shared.unsqueeze(2).expand_as(x)
    target=shared.unsqueeze(2).expand_as(x) if mode=='qkv' else x
    if matched:
        target=target*torch.sqrt((orig*orig).sum(-1,keepdim=True)/(target*target).sum(-1,keepdim=True))
    a,b=replace_reads(x,mode,matched)
    torch.testing.assert_close(a,orig,rtol=1e-14,atol=1e-14)
    torch.testing.assert_close(b,target,rtol=1e-14,atol=1e-14)

@pytest.mark.parametrize('matched',(False,True))
def test_output_formula_independent(matched):
    x=torch.randn(2,5,4,16,dtype=torch.float64)
    mean=(x[:,:,0]+x[:,:,1]+x[:,:,2]+x[:,:,3])/4
    expected=mean.unsqueeze(2).expand_as(x)
    if matched:expected=expected*(x.norm(dim=-1,keepdim=True)/expected.norm(dim=-1,keepdim=True))
    torch.testing.assert_close(replace_outputs(x,matched),expected,rtol=1e-14,atol=1e-14)

@pytest.mark.parametrize('family',('HC','MHC','GR'))
@pytest.mark.parametrize('mode',('qkv','merged'))
@pytest.mark.parametrize('matched',(False,True))
def test_real_normalization_read_and_qkv_formula(family,mode,matched):
    m=evaluation_copy(model(family,mode),Intervention('read','all',matched))
    layer=m.layers[0];h=torch.randn(2,5,4,16,dtype=torch.float64)
    with preserved_evaluation(m):
        reads,res,post,_=layer.controllers[0](h)
        normalized=layer.attention_norm(reads[..., [1,2,3],:])
        shared=sum(normalized[...,i,:] for i in range(3))/3
        original=normalized if mode=='qkv' else shared[...,None,:].expand_as(normalized)
        target=shared[...,None,:].expand_as(normalized) if mode=='qkv' else normalized
        if matched:target=target*original.norm(dim=-1,keepdim=True)/target.norm(dim=-1,keepdim=True)
        m.measurements=[]
        result,kv,trace=m._generic_layer(layer,h,torch.arange(5),None,0,True)
        for i,key in enumerate(('q','k','v')):
            expected=F.linear(target[...,i,:],layer.qkv.weight[i*16:(i+1)*16]).reshape(2,5,2,8).transpose(1,2)
            torch.testing.assert_close(trace[key],expected,rtol=1e-12,atol=1e-12)
        # GR must have exactly the host normalization, no inserted second Norm.
        if family=='GR':assert isinstance(layer.attention_norm,torch.nn.Identity)

@pytest.mark.parametrize('family',('HC','MHC','GR'))
@pytest.mark.parametrize('matched',(False,True))
def test_output_replacement_precedes_original_post_and_preserves_ffn(family,matched):
    old=model(family,'qkv_o');new=evaluation_copy(old,Intervention('write','all',matched))
    layer=new.layers[0];h=torch.randn(2,5,4,16,dtype=torch.float64)
    with preserved_evaluation(old),preserved_evaluation(new):
        reads,res,post,ctrl=layer.controllers[0](h)
        a,_,_=old._attention(old.layers[0],reads,torch.arange(5),None,0,True)
        outputs=torch.stack([layer.output(a),*(p(a) for p in layer.side_outputs)],-2)
        average=outputs.sum(-2,keepdim=True)/4
        used=average.expand_as(outputs)
        if matched:used=used*outputs.norm(dim=-1,keepdim=True)/used.norm(dim=-1,keepdim=True)
        after=res+post[...,None]*used
        read,res2,post2,_=layer.controllers[1](after)
        f=layer.ffns['0'](layer.ffn_norm(read))
        expected=res2+post2[...,None]*f[...,None,:]
        new.measurements=[]
        actual,_,trace=new._generic_layer(layer,h,torch.arange(5),None,0,True)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    assert torch.equal(trace['attention_controller']['write'],ctrl['write'])
    for key in old.state_dict():assert torch.equal(old.state_dict()[key],new.state_dict()[key])

def test_rms_zero_no_epsilon_and_zero_target():
    with pytest.raises(UndefinedRMS) as e:match_rms(torch.zeros(2,3,8),torch.ones(2,3,8))
    assert e.value.count==6
    assert torch.equal(match_rms(torch.ones(2,3,8),torch.zeros(2,3,8)),torch.zeros(2,3,8))
    x=torch.tensor([[[1.,2.],[-1.,-2.],[2.,4.],[-2.,-4.]]])
    with pytest.raises(UndefinedRMS):replace_outputs(x,True)

def test_geometry_undefined_slots_not_orthogonality():
    x=torch.tensor([[[1.,0.],[0.,0.],[-1.,0.],[0.,1.]]])
    v=geometry(x)
    assert v['zero_count_per_slot']==[0,1,0,0]
    assert v['pairs'][0]['cosine_mean'] is None
    assert v['pairs'][1]['cosine_mean']==-1
    assert v['pairs'][2]['cosine_mean']==0
    assert v['stream_difference_energy']==pytest.approx(.6875)

def test_context_restores_rng_flags_after_error():
    m=model('HC','qkv');m.layers[0].eval();flags=[x.training for x in m.modules()];rng=rng_state()
    with pytest.raises(RuntimeError):
        with preserved_evaluation(m):torch.rand(3);raise RuntimeError('intentional fixture')
    assert same_tree(rng,rng_state()) and flags==[x.training for x in m.modules()]

def test_reject_unsupported_modes_and_cache():
    with pytest.raises(ValueError):evaluation_copy(model('HC','base'),Intervention())
    with pytest.raises(ValueError):evaluation_copy(model('HC','qkv'),Intervention('write'))
    with pytest.raises(ValueError):evaluation_copy(model('HC','qkv_o'),Intervention('read'))
    m=evaluation_copy(model('HC','qkv'),Intervention())
    with pytest.raises(ValueError):m(torch.tensor([[1,2]]),use_cache=True)
