import copy,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pytest
import torch
from qstreams_attn_transfer_s45p1 import runtime as r,control as c,report
from qstreams_attn_transfer_supplement_run.catalog import CONDITIONS,core_variant
from qstreams_attn_transfer_supplement_run.diagnostics import opening_snapshot,observe_opening,opening_report,measure
from qstreams_attn_transfer_supplement_run.storage import save_checkpoint,load_checkpoint
from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig
from qstreams_v2_32.training import optimizer_for,train_step,rng_state
from qstreams_v2_32.data import BatchStream

class Data:
    context=8;targets=80
    def __init__(self,split='train'):
        self.split=split;self.tokens=np.random.default_rng(19).integers(0,41,81,dtype=np.uint16)
    def __len__(self):return 10
    def window(self,i):return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]

def identity(idx,precision='fp64'):
    family,mode=CONDITIONS[idx]
    return r.make_identity(family,mode,ModelConfig(layers=3,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant=core_variant(family),seed=1001,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision=precision,micro_batch=2,output_chunk=7),source='CPU-fixture',
        data={'synthetic':True},environment={'device':'cpu'},phase='cpu_fixture',rank=4)

def eq(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:eq(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):eq(x,y)
    else:assert a==b

@pytest.mark.parametrize('idx',range(15))
@pytest.mark.parametrize('precision',['fp64','bf16'])
def test_all15_restore_next_update_and_qualified_path(idx,precision,tmp_path):
    i=identity(idx,precision);m=r.build_model(i);inner=r.inner_identity(i)[1]
    b=r.adapter(idx).build_model(inner);eq(m.state_dict(),b.state_dict())
    tc=TrainConfig(**i['train']);o=optimizer_for(m,tc);bo=optimizer_for(b,tc);s=BatchStream(Data(),1001,2)
    opening=opening_snapshot(m)
    for k in range(2):
        x,y,_=s._read(k);eq(train_step(m,o,x,y,tc,k),train_step(b,bo,x,y,tc,k));s.consumed=k+1
        observe_opening(m,opening,k+1);eq(m.state_dict(),b.state_dict());eq(o.state_dict(),bo.state_dict())
    assert opening_report(opening,2)['passed']
    path=tmp_path/'state.pt';save_checkpoint(path,r.checkpoint(m,o,s,i,2,1,opening=opening,diagnostics_done=[0,1]))
    x,y,_=s._read(2);expected=train_step(m,o,x,y,tc,2)
    n=r.build_model(i);no=optimizer_for(n,tc);ns=BatchStream(Data(),1001,2)
    assert r.restore(load_checkpoint(path),n,no,ns,i)==(2,1)
    x,y,_=ns._read(2);eq(expected,train_step(n,no,x,y,tc,2));eq(m.state_dict(),n.state_dict());eq(o.state_dict(),no.state_dict())
    wrong=load_checkpoint(path);wrong['format']='at1-supplement45-full-state-v1'
    before=copy.deepcopy(n.state_dict())
    with pytest.raises(RuntimeError):r.restore(wrong,n,no,ns,i)
    eq(before,n.state_dict())

@pytest.mark.parametrize('idx',[0,4,7,9,10,11,12,14])
def test_whole_loop_interrupt_restore_diagnostics(idx,tmp_path):
    i=identity(idx,'bf16');fn=r.training_function();folder=tmp_path/'run'
    with pytest.raises(KeyboardInterrupt):fn(folder,i,Data(),Data('dev'),fixture_interrupt_after=2,diagnostic_windows=2)
    result=fn(folder,i,Data(),Data('dev'),resume=True,diagnostic_windows=2)
    assert result['steps']==5 and result['tokens']==80 and result['complete_model_optimizer_rng_cursor']
    assert result['diagnostics_done']==[0,1,3,5]
    final=load_checkpoint(folder/'final.pt');assert final['identity']==i and final['format']==r.FORMAT
    with pytest.raises(FileExistsError):fn(folder,i,Data(),Data('dev'),diagnostic_windows=2)

@pytest.mark.parametrize('idx',range(15))
def test_identity_rejects_missing_execution(idx):
    v=identity(idx);del v['production_execution'];v['sha256']=r.base.digest({k:x for k,x in v.items() if k!='sha256'})
    with pytest.raises(RuntimeError):r.validate_identity(v)

@pytest.mark.parametrize('idx',[0,4,7])
def test_audit_uses_qualified_private_copy_and_preserves_state(idx):
    i=identity(idx,'bf16');m=r.build_model(i);x,y,_=BatchStream(Data(),1001,2)._read(0)
    x,y=x.token_ids,y.token_ids;m.loss(x,y).loss.backward();before=copy.deepcopy(m.state_dict());rng=rng_state()
    numeric=r.audit(m,(x,y),Data('dev'))
    assert numeric['limits']['ce']==.0005 and numeric['limits']['gradient_relative']==.12
    assert numeric['family']==CONDITIONS[idx][0] and numeric['mode']==CONDITIONS[idx][1]
    eq(before,m.state_dict());eq(rng,rng_state())

def test_allocator_exact_condition_no_parent_override():
    for idx in range(15):
        env=r.mr3.environment_for(idx,{})
        assert env==({'PYTORCH_CUDA_ALLOC_CONF':r.mr3.CONFIG} if idx==7 else {})
    with pytest.raises(RuntimeError):r.mr3.environment_for(0,{'PYTORCH_ALLOC_CONF':'backend:cudaMallocAsync'})

def test_gpu_requires_validated_current_approval():
    r.APPROVED=None
    with pytest.raises(RuntimeError,match='authorization'):r.build_model(identity(0),'cuda')

def test_original_clock240_and_coverage_rejects_wait():
    a={'approved':True,'human_authorization':'批准','cap_hours':240,'clock_reset':False,'idle_exclusions':False,
       'F1_hours_transferred':0,'original_clock_sha256':c.CLOCK,'original_anchor':c.ANCHOR}
    now=lambda:datetime.fromisoformat('2026-10-08T07:00:00+00:00')
    g=c.Budget(Path('.'),a,'approval',{'start':c.ANCHOR},c.CLOCK,now=now,monotonic=lambda:100)
    assert 70*3600<g.remaining_seconds()<71*3600
    with pytest.raises(RuntimeError):g.check(reserve_seconds=72*3600)
    with pytest.raises(RuntimeError):c.Budget(Path('.'),{**a,'cap_hours':250},'approval',{'start':c.ANCHOR},c.CLOCK,now=now)

def test_complete_quote_remaining_order_and_final_reserve():
    q={'rows':[{'seconds':{k:1 for k in (*c.TRAIN_PARTS,'final_audit','full_dev','backup')}} for _ in range(45)]}
    assert c.remaining_cost(q,0,0,0)==1.25*45*7+4*3600
    assert c.remaining_cost(q,45,45,45)==1.25*45+4*3600
    with pytest.raises(RuntimeError):c.remaining_cost(q,1,2,0)

def test_child_failure_is_preserved_without_retry(tmp_path):
    child=tmp_path/'fail.py';marker=tmp_path/'attempt'
    child.write_text('from pathlib import Path\nPath('+repr(str(marker))+').open("x").close()\nraise SystemExit(3)\n')
    class Guard:
        def check(self):pass
    with pytest.raises(RuntimeError):c.supervise([sys.executable,str(child)],os.environ.copy(),tmp_path,tmp_path/'job',Guard(),10)
    stop=json.loads((tmp_path/'job/stop.json').read_text());assert stop['returncode']==3 and marker.exists()
    with pytest.raises(FileExistsError):c.supervise([sys.executable,str(child)],os.environ.copy(),tmp_path,tmp_path/'job',Guard(),10)

def test_all144_seed_contrasts_and_original_statuses():
    rows=[{**j,'ce':n/1000+j['seed']/100000,'numeric_status':'numerical_failure' if n<48 else 'passed'} for n,j in enumerate(report.combined_order())]
    old={'paired_contrasts':{'preserved':17}}
    cells,effects=report.aggregate(rows,old)
    assert len(cells)==48 and effects['original_R1_unchanged']==old['paired_contrasts']
    assert len(effects['R2_HC'])==35 and len(effects['R6_standard_reference'])==11
    indexed={(x['condition'],x['seed']):x['ce'] for x in rows}
    for family,values in effects.items():
        if family=='original_R1_unchanged':continue
        for value in values.values():
            for seed in report.SEEDS:
                assert value['by_seed'][str(seed)]==sum(w*indexed[c,seed] for c,w in value['weights'].items())
    with pytest.raises(RuntimeError):report.aggregate(rows[:-1],old)
