"""End-to-end CPU fixture of the saved-window pipeline, never a GPU receipt."""
import json
import pytest
import torch
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_v2_32.config import ModelConfig,RuntimeConfig
from qstreams_mechanism_v1 import runner
from qstreams_mechanism_v1.interventions import Intervention,evaluation_copy
from qstreams_mechanism_v1.plan import arms,sha,write_new
from qstreams_mechanism_v1.recompute import review_results,finite_scalars

@pytest.mark.parametrize('family',('HC','MHC','GR'))
@pytest.mark.parametrize('mode',('qkv','merged','qkv_o'))
def test_saved_window_pipeline_cpu_fixture(tmp_path,monkeypatch,family,mode):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setattr(runner,'enforce_memory',lambda p:{'allocated_bytes':0,'reserved_bytes':0})
    monkeypatch.setattr(runner,'window',lambda ds,index:(torch.tensor([[1,2,3]]),torch.tensor([[2,3,4]])))
    models=[]
    for seed in (1001,2002,3003):
        models.append({'run':f'{seed}-{family}-{mode}','family':family,'mode':mode,'seed':seed,
            'checkpoint':{'sha256':'synthetic-no-checkpoint-read'},'arms':[
                {'kind':a.kind,'scope':a.scope,'matched_rms':a.matched_rms,'name':a.name} for a in arms(mode)]})
    p={'models':models,'context':3,'evaluation_windows':[16,17]};path=tmp_path/'plan.json';write_new(path,p)
    for entry in models:
        m=TransferDecoder(ModelConfig(layers=16,width=8,heads=1,context=4,vocab=9),family,mode,entry['seed'],RuntimeConfig(precision='fp32'))
        out=tmp_path/entry['run'];out.mkdir()
        result=runner.score(evaluation_copy(m,Intervention()),None,p,entry,out,sha(path))
        assert result['state_unchanged'] and result['rng_restored']
        assert all(a['status']=='complete' for a in result['arms'].values())
        write_new(out/'result.json',result)
    review=review_results(path,tmp_path,tmp_path/'review.json')
    assert len(review['rows'])==27 and len(review['host_seed_summaries'])==9
    assert review['host_seed_summaries'][0]['seeds']==[1001,2002,3003]

def test_nonfinite_saved_geometry_rejected():
    with pytest.raises(FloatingPointError):finite_scalars({'geometry':[{'cosine_mean':float('nan')}]})
