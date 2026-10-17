from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
import torch

from qstreams_v2_32.config import CONDITIONS,ModelConfig,RuntimeConfig,TrainConfig
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.training import configure_numerics,run_training
from qstreams_v2_32.data import TokenDataset
from qstreams_v2_32.artifacts import atomic_json,load_checkpoint
from qstreams_v2_32_depth.collect import DepthSpec
from qstreams_v2_32_depth_runner.measurement import measure,fingerprint,compare_reference,training_callback
from qstreams_v2_32_depth_runner.run import exclusive,budget_admissible

SPEC=DepthSpec(windows=(0,1),token_positions=(0,3,7))
class Windows:
    split='dev'
    def window(self,i):
        a=(np.arange(9)+i*3)%41;return a[:-1],a[1:]

@pytest.mark.parametrize('condition',CONDITIONS,ids=lambda c:c.key)
def test_all_shapes_callback_correctness_and_resident_state(tmp_path,condition):
    configure_numerics(19,'cpu')
    c=replace(ModelConfig.tiny(),layers=3 if condition.layers==32 else 2)
    model=Decoder(c,condition.variant,19,RuntimeConfig(precision='fp32',output_chunk=3))
    with torch.no_grad():
        for p in model.parameters():p.add_(torch.randn_like(p)*.002)
    r=measure(model,Windows(),tmp_path/'measure',spec=SPEC,repeats=1)
    assert r['status']=='complete' and not r['gpu_measured'] and r['parameter_updates'] is False
    assert r['resident_state']['optimizer_bytes']>2*r['resident_state']['parameter_bytes']
    assert r['rows'][0]['state_preserved'] and r['rows'][0]['correctness']['status']=='passed'

def test_lock_collision_preserves_other_owners_and_releases_owned(tmp_path):
    atomic_json(tmp_path/'depth.lock',{'pid':-1})
    with pytest.raises(FileExistsError):
        with exclusive(tmp_path):pass
    assert not (tmp_path/'writer.lock').exists()
    assert json.loads((tmp_path/'depth.lock').read_text())=={'pid':-1}

def test_budget_no_reset_and_reserve():
    b={'allocation_hours':42,'used_hours':32,'clock_reset':False,'formal_authorized':False}
    budget_admissible(b,14400)
    with pytest.raises(RuntimeError):budget_admissible({**b,'used_hours':38},14400)
    with pytest.raises(RuntimeError):budget_admissible({**b,'allocation_hours':48},14400)
    with pytest.raises(RuntimeError):budget_admissible({**b,'clock_reset':True},14400)

def test_reference_rejects_real_difference():
    ref=[{'dev_window':0,'ce':2.,'embedding_gradient_l2':1.}]
    detail={'windows':[{'dev_window':0,'ce_mean_nat_per_token':2.1,'embedding_gradient':{'l2_total':1.}}]}
    assert compare_reference(ref,detail,'fp32')['status']=='failed'

def test_actual_cpu_training_callback_keeps_four_timepoints_and_identical_updates(tmp_path):
    configure_numerics(19,'cpu');root=tmp_path/'fixture';data=root/'data';data.mkdir(parents=True)
    splits={}
    for split,n in [('train',160),('dev',64)]:
        p=data/split;p.mkdir();a=(np.arange(n+1)%41).astype('<u2');a.tofile(p/'tokens.bin')
        splits[split]={'target_tokens':n,'shards':[{'file':'tokens.bin','tokens':n+1}]}
    atomic_json(data/'manifest.json',{'sha256':'synthetic-cpu-fixture','splits':splits})
    config=ModelConfig.tiny();cfg=TrainConfig(variant='GR',seed=19,nominal_tokens=160,batch=2,context=8)
    runtime=RuntimeConfig(precision='fp32',micro_batch=1,output_chunk=3)
    dev=TokenDataset(data,'dev',64,context=8)
    callback=training_callback(dev,snapshot_kind='cpu_fixture',spec=SPEC)
    run_training(root,root/'plain',cfg,runtime,model_config=config,ledger=None,phase='development',device='cpu')
    run_training(root,root/'observed',cfg,runtime,model_config=config,ledger=None,phase='development',device='cpu',mechanism=callback)
    a=load_checkpoint(root/'plain/final.pt');b=load_checkpoint(root/'observed/final.pt')
    for name in ('model','optimizer','rng','data','scheduler'):assert fingerprint(a[name])==fingerprint(b[name])
    assert [json.loads((root/'observed'/f'analysis-{s}.depth.json').read_text())['fraction'] for s in (0,1,5,10)]==[0.,.1,.5,1.]
