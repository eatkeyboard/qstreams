import numpy as np
import pytest
import torch
from qstreams_v2_32.config import GROUPS,ModelConfig,RuntimeConfig
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.diagnostics import mechanism,gate_diagnostic
from qstreams_v2_32.boundaries import gr_barrier,materialize_read

class Windows:
    def window(self,index):
        tokens=(np.arange(9)+index)%41
        return tokens[:-1],tokens[1:]

@pytest.mark.parametrize('variant',GROUPS)
def test_diagnostics_live_tensors(tmp_path,variant):
    m=Decoder(ModelConfig.tiny(),variant,19,RuntimeConfig(precision='fp64'))
    row=mechanism(m,Windows(),tmp_path/'diagnostic.json',0.)
    assert len(row['windows'])==8 and len(row['windows'][0]['layers'])==3
    if variant=='F_G_bal':
        g=row['windows'][0]['layers'][0]['broadcast_gates']
        assert g['mean']==[1,1,1] and g['std_across_tokens']==[0,0,0]

def test_constant_gate_diagnostic_is_separate_and_reversible(tmp_path):
    m=Decoder(ModelConfig.tiny(),'F_G_bal',19,RuntimeConfig(precision='fp64'))
    before={k:v.clone() for k,v in m.state_dict().items()}
    row=gate_diagnostic(m,Windows(),tmp_path/'gate.json')
    assert len(row['rows']['dynamic']['CE_each_window'])==256
    assert all(v['delta_CE_vs_dynamic']==0 for v in row['rows'].values())
    assert m.gate_mode=='dynamic' and m.gate_constants is None
    assert all(torch.equal(before[k],v) for k,v in m.state_dict().items())

def test_materialization_value_and_gradient():
    x=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
    y=gr_barrier(x);assert torch.equal(x,y) and x.data_ptr()!=y.data_ptr()
    g=torch.randn_like(x);(y*g).sum().backward();assert torch.equal(x.grad,g)
    with torch.no_grad():
        z=materialize_read(x);assert torch.equal(z,x) and z.data_ptr()!=x.data_ptr()

def test_backend_path_precision_and_real_cached_offset():
    from qstreams_v2_32.validation import inference_backend
    m=Decoder(ModelConfig.tiny(),'MUDD',19,RuntimeConfig(precision='fp32'))
    rows=inference_backend(m,torch.arange(8)[None])
    assert rows['cache']['cache_length']==7 and rows['cache']['input_shape']==[1,1]
    assert rows['fp64_explicit']['precision']=='fp64' and not rows['fp64_explicit']['compiled']
    assert rows['fp32_native']['precision']=='fp32' and not m.reference_attention

def test_compile_guard_nested_and_exception(tmp_path,monkeypatch):
    from qstreams_v2_32.compile_guard import compilation_guard
    from qstreams_v2_32.artifacts import read_json
    path=tmp_path/'guard.json';monkeypatch.setenv('QSTREAMS_V2_32_COMPILE_GUARD',str(path))
    with pytest.raises(ValueError):
        with compilation_guard(True):
            first=read_json(path)
            with compilation_guard(True):assert read_json(path)==first
            assert read_json(path)['active']
            raise ValueError('fixture')
    assert not read_json(path)['active']
