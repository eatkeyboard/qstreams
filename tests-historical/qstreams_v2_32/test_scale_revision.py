"""Depth/namespace/continuation regressions specific to the authorized 32-layer revision."""
from dataclasses import replace
import hashlib
import pytest
import torch
from qstreams_v2_32.config import (CONDITIONS,MAIN,MECHANISM,ModelConfig,RuntimeConfig,
                                  namespace_seed,protocol,formal_order,TrainConfig)
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.costs import profiling_admission,pilot_cost,effective_clock

def test_scientific_depth_and_fixed_recipe():
    p=protocol()
    assert [(c.layers,c.variant) for c in CONDITIONS]==[(32,v) for v in MAIN]+[(16,v) for v in MECHANISM]
    assert p['statistics']['layers']==32 and p['formal_order']==formal_order()
    assert len(formal_order())==39 and p['budget']['formal_quote_ceiling_hours']==300
    assert p['budget']['formal_hours'] is None and p['revision']['formal_authorized'] is False
    assert ModelConfig().parameters('B')==33_374_464
    assert ModelConfig().parameters('F_B_bal')==ModelConfig().parameters('B_FULL')==39_469_312
    assert ModelConfig().parameters('F_G_bal')==39_493_213
    for c,row in zip(CONDITIONS,p['conditions']):
        assert c.key==row['key'] and c.model_config().parameters(c.variant)==row['parameters']
    cfg=TrainConfig();assert cfg.steps==30517 and cfg.actual_tokens==999981056

def test_original_initialization_and_window_namespace():
    for n in ('embedding','layers.0.output','training-window-order'):
        expected=int.from_bytes(hashlib.sha256(f'qstreams-v2.0/19/{n}'.encode()).digest()[:8],'little')%(2**63-1)
        assert namespace_seed(19,n)==expected

@pytest.mark.parametrize('variant',MAIN)
@pytest.mark.parametrize('precision',['fp64','fp32'])
def test_actual32_updated_causality_and_cache(variant,precision):
    c=ModelConfig(layers=32,width=8,heads=1,context=4,vocab=13)
    rt=RuntimeConfig(precision=precision,micro_batch=1)
    m=Decoder(c,variant,19,rt);x=torch.tensor([[1,2,3,4]]);y=(x+1)%13
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    m.loss(x,y).loss.backward();opt.step();opt.zero_grad()
    tol=dict(atol=1e-9,rtol=1e-7) if precision=='fp64' else dict(atol=1e-5,rtol=1e-4)
    with torch.no_grad():
        ref=m(x,return_logits=True).logits
        future=x.clone();future[:,2:]+=1
        assert torch.equal(ref[:,:2],m(future,return_logits=True).logits[:,:2])
        parts=[];cache=None
        for i in range(4):
            out=m(x[:,i:i+1],cache=cache,use_cache=True,return_logits=True)
            cache=out.cache;parts.append(out.logits)
        torch.testing.assert_close(torch.cat(parts,1),ref,**tol)

def test_partial_unknowns_not_slowest_copies_and_no_clock_reset():
    assert pilot_cost({}, {})['full_quote_available'] is False
    v=profiling_admission(9,2*3600,2,900)
    assert v['feasible'] and v['full_remaining_cost']=='unknown_until_all_13_measured'
    assert not profiling_admission(35,0,2,900)['feasible']
    assert not profiling_admission(9,0,5.9,900)['feasible']
    a=effective_clock(15,7.769678317,15-11.755701401)
    assert a['used_hours']>7.769678317 and abs(a['excluded_hours']-3.986023084)<1e-8

def test_native_formal_guard_on_real_continuation_root(tmp_path,monkeypatch):
    from qstreams_v2_32 import continuation
    from qstreams_v2_32.workflow import approve_formal,freeze,require_frozen
    (tmp_path/'authorization-d3.json').write_text('{}')
    monkeypatch.setattr(continuation,'authorization',lambda root: {'formal_authorized':False})
    for f,args in ((approve_formal,(tmp_path,300,'unapproved')), (freeze,(tmp_path,)), (require_frozen,(tmp_path,))):
        with pytest.raises(PermissionError,match='development-only'):f(*args)
