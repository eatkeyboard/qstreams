from dataclasses import replace
import copy
import json
from types import SimpleNamespace
import torch
import pytest
from qstreams_v2_32.config import CONDITIONS,ModelConfig,RuntimeConfig,protocol
from qstreams_v2_32.model import Decoder
from qstreams_v2_32 import validation as original
from qstreams_v2_32_logging import validation as observed
from qstreams_v2_32_logging.evidence import Journal,CURRENT


def model(variant='F_G_bal'):
    return Decoder(ModelConfig.tiny(),variant,19,RuntimeConfig(precision='fp32',micro_batch=2,output_chunk=8))


def events(j):
    return [json.loads((j.directory/r['path']).read_text()) for r in json.loads(j.path.read_text())['events']]


@pytest.mark.parametrize('condition',CONDITIONS,ids=lambda c:c.key)
def test_same_measurements_and_unchanged_parameters(condition,tmp_path,monkeypatch):
    m=model(condition.variant)
    x=torch.randint(0,m.config.vocab,(2,8));y=torch.randint(0,m.config.vocab,(2,8))
    optimizer=torch.optim.AdamW(m.parameters(),lr=.001)
    m.loss(x,y).loss.backward();optimizer.step();m.zero_grad(set_to_none=True)
    state={n:v.detach().clone() for n,v in m.state_dict().items()}
    backend=lambda *args:{'fixture':'backend measured separately'}
    monkeypatch.setattr(original,'backend_receipt',backend);monkeypatch.setattr(observed,'backend_receipt',backend)
    expected=original.execution_check(m,x,y)
    j=Journal(tmp_path/'observed',{});token=CURRENT.set(j)
    try:actual=observed.execution_check(m,x,y)
    finally:CURRENT.reset(token)
    assert actual==expected
    assert all(torch.equal(m.state_dict()[n],v) for n,v in state.items())
    assert 'gradient_comparison' in [e['stage'] for e in events(j)]
    assert [r['batch'] for r in actual['inference']]==[1,2]


def test_scalar_exceedance_saved_before_exception(tmp_path,monkeypatch):
    m=model();x=torch.randint(m.config.vocab,(2,8));y=x.clone()
    helper=observed.gradient_errors
    def fail(a,b,limits,strict):
        r=helper(a,b,limits,strict);n='layers.0.broadcast_gates.0.bias'
        v=r['parameters'][n];v.update(delta_norm=1.856056769611314e-6,reference_norm=9.498206054558977e-6,bound_ratio=1.1822828195310573)
        r.update(passed=False,maximum_bound_ratio=1.1822828195310573,whole_model_relative_l2=.00724931551177698)
        return r
    monkeypatch.setattr(observed,'gradient_errors',fail)
    j=Journal(tmp_path/'failed',{});token=CURRENT.set(j)
    try:
        with pytest.raises(original.CandidateRejected,match='tensor_exceedances=1') as exc:
            observed.execution_check(m,x,y)
    finally:CURRENT.reset(token)
    row=next(e for e in events(j) if e['stage']=='gradient_comparison')
    assert row['summary']['whole_model_passed']
    assert row['summary']['tensor_exceedance_count']==1
    assert row['summary']['maximum_bound_ratio']==1.1822828195310573
    assert exc.value.reason_code=='gradient_vs_eager'


def test_later_failure_does_not_erase_gradient_metrics(tmp_path,monkeypatch):
    m=model();x=torch.randint(m.config.vocab,(2,8));y=x.clone()
    monkeypatch.setattr(observed,'tensor_errors',lambda *a,**kw:(_ for _ in ()).throw(FloatingPointError('nonfinite inference')))
    j=Journal(tmp_path/'partial',{});token=CURRENT.set(j)
    try:
        with pytest.raises(FloatingPointError):observed.execution_check(m,x,y)
    finally:CURRENT.reset(token)
    stages=[r['stage'] for r in events(j)]
    assert 'gradient_comparison' in stages and stages[-1]=='inference_properties'


def test_nonfinite_and_repeat_failures_are_explained(tmp_path,monkeypatch):
    for kind in ('nonfinite','repeat'):
        m=model();old=m.loss;calls=[0];x=torch.randint(m.config.vocab,(2,8));y=x.clone()
        def bad(*args,**kwargs):
            calls[0]+=1;out=old(*args,**kwargs)
            return SimpleNamespace(loss=out.loss*(float('nan') if kind=='nonfinite' else 1+calls[0]*.01))
        monkeypatch.setattr(m,'loss',bad)
        j=Journal(tmp_path/kind,{});token=CURRENT.set(j)
        try:
            with pytest.raises((FloatingPointError,original.CandidateRejected)):observed.execution_check(m,x,y)
        finally:CURRENT.reset(token)
        rows=events(j)
        if kind=='nonfinite':
            r=rows[-1];assert not r['loss_finite'] and r['nonfinite_gradients']
        else:
            r=rows[-1];assert not r['passed'] and r['differing_tensors']

