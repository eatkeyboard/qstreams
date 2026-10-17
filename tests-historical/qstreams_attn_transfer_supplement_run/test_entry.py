import copy
import random
import numpy as np
import pytest
import torch
from qstreams_v2_32.config import ModelConfig,RuntimeConfig,TrainConfig
from qstreams_v2_32.training import optimizer_for,train_step,rng_state
from qstreams_v2_32.data import BatchStream
from qstreams_attn_transfer_supplement_run.catalog import CONDITIONS,construct,core_variant,description,run_order
from qstreams_attn_transfer_supplement_run.identity import make_identity,validate_identity,digest
from qstreams_attn_transfer_supplement_run.state import build_model,checkpoint,restore
from qstreams_attn_transfer_supplement_run.storage import save_checkpoint,load_checkpoint
from qstreams_attn_transfer_supplement_run.diagnostics import measure,opening_snapshot,observe_opening,opening_report,block_inventory
from qstreams_attn_transfer_supplement_run.numerical import audit
from qstreams_attn_transfer_supplement_run.training import run_training


class Dataset:
    def __init__(self,split='train',windows=10,context=8):
        self.split,self.context,self.targets=split,context,windows*context
        self.tokens=np.random.default_rng(98).integers(0,41,self.targets+1,dtype=np.uint16)
    def __len__(self):return self.targets//self.context
    def window(self,i):
        a=i*self.context;return self.tokens[a:a+self.context],self.tokens[a+1:a+self.context+1]


def ident(family,mode,precision='fp64',layers=3):
    return make_identity(family,mode,ModelConfig(layers=layers,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant=core_variant(family),seed=1001,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision=precision,micro_batch=2,output_chunk=7),
        source='CPU-synthetic',data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)


def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


@pytest.mark.parametrize('family,mode',CONDITIONS)
@pytest.mark.parametrize('precision',['fp64','bf16'])
def test_all15_exact_next_update_and_initialization(family,mode,precision,tmp_path):
    identity=ident(family,mode,precision); model=build_model(identity)
    direct=construct(model.config,family,mode,1001,model.runtime,4)
    equal(model.state_dict(),direct.state_dict())
    del direct
    tc=TrainConfig(**identity['train']);opt=optimizer_for(model,tc);stream=BatchStream(Dataset(),1001,2)
    opening=opening_snapshot(model)
    for step in range(2):
        x,y,_=stream._read(step);train_step(model,opt,x,y,tc,step);stream.consumed=step+1
        observe_opening(model,opening,step+1)
    assert opening_report(opening,2)['passed']
    path=tmp_path/'state.pt'
    save_checkpoint(path,checkpoint(model,opt,stream,identity,2,1.2,opening=opening,diagnostics_done=[0,1]))
    draws=[random.random(),np.random.random(),torch.rand(7)]
    x,y,_=stream._read(2); result=train_step(model,opt,x,y,tc,2)
    recovered=build_model(identity);opt2=optimizer_for(recovered,tc);stream2=BatchStream(Dataset(),1001,2)
    state=load_checkpoint(path); assert restore(state,recovered,opt2,stream2,identity)==(2,1.2)
    equal(draws,[random.random(),np.random.random(),torch.rand(7)])
    x,y,_=stream2._read(2);equal(result,train_step(recovered,opt2,x,y,tc,2))
    equal(model.state_dict(),recovered.state_dict());equal(opt.state_dict(),opt2.state_dict())
    assert state['diagnostics_done']==[0,1] and stream2.consumed==2


@pytest.mark.parametrize('family,mode',CONDITIONS)
def test_diagnostics_actual_slots_no_state_mutation(family,mode):
    identity=ident(family,mode);model=build_model(identity)
    x,y,_=BatchStream(Dataset(),1001,2)._read(0)
    model.train();model.loss(x,y).loss.backward()
    params=copy.deepcopy(model.state_dict());grads={n:p.grad.clone() for n,p in model.named_parameters()};rng=rng_state()
    result=measure(model,Dataset('dev'),windows=2)
    equal(params,model.state_dict());equal(grads,{n:p.grad for n,p in model.named_parameters()});equal(rng,rng_state());assert model.training
    assert result['family']==family and result['mode']==mode
    last=result['windows'][0]['layers'][-1]
    if mode.endswith('_main'):
        assert last['streams']['streams_after']['slots']==[0]
        assert last['streams']['attention_updates']['slots']==(list(range(4)) if family=='JOINT_FFN' else [0])
    if family=='ATTNRES_FULL':assert last['depth']['attnres_final_weights']['shape'][-1]==7
    if family=='DEPTH_ATTN':assert last['depth']['depth_sources']==[0,1,2]


@pytest.mark.parametrize('family,mode',CONDITIONS)
def test_private_final_audit_uses_same_family_and_preserves_state(family,mode):
    identity=ident(family,mode,'bf16');model=build_model(identity)
    x,y,_=BatchStream(Dataset(),1001,2)._read(0);x,y=x.token_ids,y.token_ids
    model.loss(x,y).loss.backward();params=copy.deepcopy(model.state_dict())
    grads={n:p.grad.clone() for n,p in model.named_parameters()};rng=rng_state()
    result=audit(model,(x,y),Dataset('dev'))
    assert result['family']==family and result['mode']==mode
    assert result['limits']['ce']==.0005 and result['limits']['gradient_relative']==.12
    assert result['inference']['caches']['token']['length']==8
    equal(params,model.state_dict());equal(grads,{n:p.grad for n,p in model.named_parameters()});equal(rng,rng_state())


@pytest.mark.parametrize('family,mode,blocks',[
    ('JOINT_FFN','qkv_o_bottleneck',240),('JOINT_FFN','qkv_o_bottleneck_main',237),
    ('INDEPENDENT_FFN','qkv_o_independent',240),('INDEPENDENT_FFN','qkv_o_independent_main',231),
    ('SINGLE_STANDARD','ffn_4d',96),('SINGLE_MATCHED','ffn_5p5d',96)])
def test_real_depth16_live_inventory_and_opening(family,mode,blocks):
    identity=ident(family,mode,layers=16);model=build_model(identity)
    assert len(block_inventory(model))==blocks
    tc=TrainConfig(**identity['train']);opt=optimizer_for(model,tc);stream=BatchStream(Dataset(),1001,2)
    record=opening_snapshot(model)
    for i in range(2):
        x,y,_=stream._read(i);train_step(model,opt,x,y,tc,i);observe_opening(model,record,i+1)
    report=opening_report(record,2);assert report['passed'] and report['removed_blocks_exempted']==0
    assert all(all(r['unit_gradient_open']) and all(r['unit_updated']) for r in report['parameters'].values())


@pytest.mark.parametrize('family,mode',CONDITIONS)
def test_actual256_meta_parameter_inventory(family,mode):
    from qstreams_attn_transfer_r2.config import parameter_count as r2
    from qstreams_attn_transfer_tc1.config import parameter_count as tc1
    c=ModelConfig(layers=16);row=description(c,family,mode)
    if family in ('HC','MHC','GR','MUDD','ATTNRES_FULL','DEPTH_ATTN'):expected=r2(c,family,mode)
    elif mode.endswith('_main'):expected=tc1(c,family,mode)
    elif family=='SINGLE_STANDARD':expected=20783360
    else:expected=23929088
    assert row['parameters']==expected


@pytest.mark.parametrize('mutation',['identity','cursor','scheduler','moment','rng','shape','optimizer_name','dtype','nonfinite','old_format'])
def test_bad_restore_is_transactional(mutation):
    i=ident('JOINT_FFN','qkv_o_bottleneck_main');m=build_model(i);t=TrainConfig(**i['train']);o=optimizer_for(m,t);s=BatchStream(Dataset(),1001,2)
    x,y,_=s._read(0);train_step(m,o,x,y,t,0);s.consumed=1
    state=copy.deepcopy(checkpoint(m,o,s,i,1,1))
    if mutation=='identity':state['identity']=ident('INDEPENDENT_FFN','qkv_o_independent_main')
    if mutation=='cursor':state['data']['consumed_batches']=0
    if mutation=='scheduler':state['scheduler']['next_lr']*=2
    if mutation=='moment':state['optimizer']['state'].pop(0)
    if mutation=='rng':state['rng'].pop('numpy')
    if mutation=='shape':state['model']['layers.2.joint_ffn.write.weight']=torch.zeros(64,16,dtype=torch.float64)
    if mutation=='optimizer_name':state['optimizer_names'][0].reverse()
    if mutation=='dtype':state['model']['embedding.weight']=state['model']['embedding.weight'].float()
    if mutation=='nonfinite':state['model']['embedding.weight'][0,0]=float('nan')
    if mutation=='old_format':state['format']='at1-full-state-v1'
    before=copy.deepcopy(m.state_dict());before_o=copy.deepcopy(o.state_dict());rng=rng_state()
    with pytest.raises((RuntimeError,FloatingPointError)):restore(state,m,o,s,i)
    equal(before,m.state_dict());equal(before_o,o.state_dict());equal(rng,rng_state());assert s.consumed==1


@pytest.mark.parametrize('family,mode',[('JOINT_FFN','qkv_o_bottleneck_main'),('INDEPENDENT_FFN','qkv_o_independent_main'),('ATTNRES_FULL','baseline'),('SINGLE_STANDARD','ffn_4d')])
def test_full_cpu_loop_resume_matches(family,mode,tmp_path):
    i=ident(family,mode)
    full=tmp_path/'full';resumed=tmp_path/'resumed'
    run_training(full,i,Dataset(),Dataset('dev'),diagnostic_windows=2)
    with pytest.raises(KeyboardInterrupt):
        run_training(resumed,i,Dataset(),Dataset('dev'),diagnostic_windows=2,fixture_interrupt_after=2)
    run_training(resumed,i,Dataset(),Dataset('dev'),diagnostic_windows=2,resume=True)
    a,b=load_checkpoint(full/'final.pt'),load_checkpoint(resumed/'final.pt')
    for key in ('model','optimizer','rng','data','scheduler','opening','diagnostics_done'):equal(a[key],b[key])
    with pytest.raises(FileExistsError):run_training(full,i,Dataset(),Dataset('dev'),diagnostic_windows=2)


@pytest.mark.parametrize('key,value',[('SA1_inherited',True),('allocated_bytes',30*2**30)])
def test_rehashed_identity_cannot_hide_policy_change(key,value):
    i=ident('HC','o_full_ffn_lora');i[key]=value;i['sha256']=digest({k:v for k,v in i.items() if k!='sha256'})
    with pytest.raises(RuntimeError):validate_identity(i)
