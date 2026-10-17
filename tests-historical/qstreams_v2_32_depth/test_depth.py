from dataclasses import replace
import json
import math
import random

import numpy as np
import pytest
import torch

from qstreams_v2_32.config import CONDITIONS, ModelConfig, RuntimeConfig
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.artifacts import source_manifest
from qstreams_v2_32.diagnostics import mechanism
from qstreams_v2_32.training import rng_state
from qstreams_v2_32_depth.collect import (DepthSpec, FROZEN_SOURCE, MixingChain,
                                       Observer, collect_depth, gate_stats)
from qstreams_v2_32_depth.integration import augment_mechanism
from qstreams_v2_32_depth.evidence import verify_file


SPEC = DepthSpec(windows=(0, 1), token_positions=(0, 3, 7))


class Windows:
    split = 'dev'
    def __init__(self, context=8, vocab=41):
        self.context, self.vocab = context, vocab
        self.reads = []
    def window(self, index):
        self.reads.append(index)
        tokens = (np.arange(self.context+1) + 3*index) % self.vocab
        return tokens[:-1], tokens[1:]


def equal_rng(a, b):
    assert a['python'] == b['python']
    assert a['numpy'][0] == b['numpy'][0]
    assert np.array_equal(a['numpy'][1], b['numpy'][1])
    assert a['numpy'][2:] == b['numpy'][2:]
    assert torch.equal(a['torch'], b['torch'])
    assert a['cuda'] == b['cuda'] is None


def numeric_close(a, b, precision):
    if precision == 'fp64':
        assert math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-7)
    else:
        assert math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-4)


@pytest.mark.parametrize('condition', CONDITIONS, ids=lambda c:c.key)
@pytest.mark.parametrize('precision', ['fp64', 'fp32'])
def test_all_configurations_observer_matches_unmodified_backward_and_preserves_state(tmp_path, condition, precision):
    config = replace(ModelConfig.tiny(), layers=4 if condition.layers == 32 else 2)
    model = Decoder(config, condition.variant, 19, RuntimeConfig(precision=precision, output_chunk=3))
    # Exercise learned-like nonzero control and distinct writes, not only initialization.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * .003)
    x, y = Windows().window(0)
    x, y = torch.tensor(x,dtype=torch.long)[None], torch.tensor(y,dtype=torch.long)[None]
    captured = []
    def keep(module, inputs, output):
        output.retain_grad()
        captured.append(output)
    handle = model.embedding.register_forward_hook(keep)
    model.train()
    expected_ce = model.loss(x, y).ce
    expected_ce.backward()
    expected_grad = float(captured[0].grad.norm())
    handle.remove()
    params = {k:v.clone() for k,v in model.state_dict().items()}
    grads = {n:p.grad.clone() if p.grad is not None else None for n,p in model.named_parameters()}
    before_rng = rng_state()
    data = Windows()
    out = collect_depth(model, data, tmp_path/'depth.json', fraction=.1,
                        snapshot_kind='cpu_fixture', spec=SPEC)
    equal_rng(before_rng, rng_state())
    assert model.training and data.reads == [0,1]
    assert all(torch.equal(v, model.state_dict()[k]) for k,v in params.items())
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad
        assert (parameter.grad is None) if grads[name] is None else torch.equal(parameter.grad, grads[name])
    row = out['windows'][0]
    assert out['head_precision'] == precision
    numeric_close(row['ce_mean_nat_per_token'], float(expected_ce.detach()), precision)
    numeric_close(row['embedding_gradient']['l2_total'], expected_grad, precision)
    assert len(row['layers']) == config.layers
    assert all(set(layer['states']) == {'before','after_attention','after'} for layer in row['layers'])
    if model.spec.family == 'role':
        assert row['layers'][-1]['states']['after']['gradient']['rms_per_stream'][1:] == [0.,0.,0.]
        assert row['layers'][-1]['side_writes_active'] is False
    if model.spec.family in ('hc','mhc'):
        for layer in row['layers']:
            for sublayer in ('attention_controller','ffn_controller'):
                chain=layer[sublayer]['residual_chain']
                assert chain['positions']==[0,3,7]
                assert np.asarray(chain['matrix_row_destination_column_source']).shape==(3,4,4)
    if model.spec.family == 'gr':
        assert len(row['layers'][0]['attention_controller']['read_gates']['mean_per_stream']) == 4
    if condition.variant == 'F_I_bal':
        assert row['layers'][0]['side_ffn']['main_broadcast']['l2_total'] == 0
    assert json.loads((tmp_path/'depth.json').read_text())['status'] == 'complete'
    assert verify_file(tmp_path/'depth.json')['status'] == 'passed'


def test_mixing_chain_direction_token_identity_and_log_rescaling():
    chain=MixingChain([7,19])
    a=torch.tensor([[[1.,2.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
                    [[1.,0.,0.,0.],[3.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]],dtype=torch.float64)
    b=a.flip(0).clone()
    chain.add(a)
    result=chain.add(b)
    for i in range(2):
        expected=np.linalg.svd(b[i].numpy() @ a[i].numpy(),compute_uv=False)
        np.testing.assert_allclose(np.power(10.,result['prefix_log10_singular_values'][i]),expected,rtol=1e-12,atol=1e-12)
    assert not np.allclose((b@a).mean(0).numpy(),(b.mean(0)@a.mean(0)).numpy())
    huge=MixingChain([0])
    for _ in range(64):
        r=huge.add(torch.eye(4,dtype=torch.float64)[None]*1e20)
    np.testing.assert_allclose(r['prefix_log10_singular_values'][0],[1280.]*4,rtol=1e-12)
    zero=huge.add(torch.zeros(1,4,4,dtype=torch.float64))
    assert zero['prefix_is_zero']==[True] and zero['prefix_log10_singular_values']==[[None]*4]


def test_gate_static_channel_differences_are_not_token_variation():
    static=torch.linspace(.01,.99,8,dtype=torch.float64)[None,None,None,:].expand(1,8,4,8)
    r=gate_stats(static,SPEC,1.)
    assert r['mean_coordinate_token_std_per_stream']==[0.]*4
    assert r['token_mean_std_per_stream']==[0.]*4
    assert r['quantiles_per_stream'][0][0]==.01 and r['quantiles_per_stream'][0][-1]==.99
    dynamic=static.clone()
    dynamic[:,0,:,:]=.5
    assert all(v>0 for v in gate_stats(dynamic,SPEC,1.)['mean_coordinate_token_std_per_stream'])


@pytest.mark.parametrize('variant',['HC','MHC','GR','F_G_bal'])
def test_actual_32_layer_tiny_width_path(variant):
    config=ModelConfig(layers=32,width=8,heads=1,context=2,vocab=13)
    model=Decoder(config,variant,19,RuntimeConfig(precision='fp64'))
    out=collect_depth(model,Windows(2,13),fraction=0.,snapshot_kind='cpu_fixture',
                      spec=DepthSpec(windows=(0,),token_positions=(0,1)))
    assert len(out['windows'][0]['layers'])==32
    if variant in ('HC','MHC'):
        assert len(out['windows'][0]['layers'][-1]['ffn_controller']['residual_chain']['positions'])==2


def test_source_identity_split_and_schedule_guards(tmp_path):
    assert source_manifest()['sha256']==FROZEN_SOURCE
    m=Decoder(ModelConfig.tiny(),'GR',19,RuntimeConfig(precision='fp64'))
    for split in ('test','holdout'):
        data=Windows();data.split=split
        with pytest.raises(ValueError,match='dev reader'):
            collect_depth(m,data,fraction=0.,snapshot_kind='cpu_fixture',spec=SPEC)
        assert not data.reads
    with pytest.raises(ValueError,match='0-7'):
        collect_depth(m,Windows(),fraction=0.,snapshot_kind='cpu_fixture',spec=replace(SPEC,windows=(8,)))
    with pytest.raises(RuntimeError,match='identity'):
        collect_depth(m,Windows(),fraction=0.,snapshot_kind='cpu_fixture',spec=SPEC,expected_source='wrong')


def test_failed_observation_restores_rng_and_source(tmp_path):
    model=Decoder(ModelConfig.tiny(),'HC',19,RuntimeConfig(precision='fp32'))
    class BadWindows(Windows):
        def window(self,index):
            if index==1:
                random.random();np.random.rand();torch.rand(10)
                raise RuntimeError('fixture read failure')
            return super().window(index)
    state=rng_state();params={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(RuntimeError,match='fixture'):
        collect_depth(model,BadWindows(),tmp_path/'not_complete.json',fraction=0.,snapshot_kind='cpu_fixture',spec=SPEC)
    equal_rng(state,rng_state())
    assert not (tmp_path/'not_complete.json').exists()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in params.items())


def test_future_callback_keeps_original_evidence_and_counts_both_costs(tmp_path):
    m=Decoder(ModelConfig.tiny(),'F_G_bal',19,RuntimeConfig(precision='fp64'))
    path=tmp_path/'analysis-0.json'
    callback=augment_mechanism(mechanism,snapshot_kind='cpu_fixture',spec=SPEC)
    result=callback(m,Windows(),path,0.)
    original=json.loads(path.read_text())
    extra=json.loads(path.with_suffix('.depth.json').read_text())
    assert 'depth_diagnostics' not in original
    assert len(original['windows'])==8 and len(extra['windows'])==2
    assert result['seconds']>=original['seconds']+extra['seconds']
    assert result['original_diagnostic_seconds']==original['seconds']
    assert extra['snapshot_kind']=='cpu_fixture'


def test_observer_restores_class_method_without_model_self_cycle():
    model=Decoder(ModelConfig.tiny(),'GR',19,RuntimeConfig(precision='fp64'))
    assert '_generic_layer' not in model.__dict__
    with Observer(model,SPEC):
        assert '_generic_layer' in model.__dict__
    assert '_generic_layer' not in model.__dict__
    assert not model.embedding._forward_hooks
    assert all(not c._forward_hooks for l in model.layers for c in l.controllers)
