from datetime import datetime
from pathlib import Path
import copy,json,os,sys
import numpy as np
import pytest
import torch
from qstreams_attn_transfer_r7p1 import runtime as r,control as c,report
from qstreams_attn_transfer_r7run.catalog import CONDITIONS
from qstreams_attn_transfer_r7run.storage import load_checkpoint,write_json
from qstreams_attn_transfer_r7run.identity import digest
from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig


class Data:
    context=8;targets=80
    def __init__(self,split='train'):
        self.split=split;self.tokens=np.random.default_rng(19).integers(0,41,81,dtype=np.uint16)
    def __len__(self):return 10
    def window(self,i):return self.tokens[i*8:i*8+8],self.tokens[i*8+1:i*8+9]


def identity(idx):
    f,m=CONDITIONS[idx]
    return r.make_identity(f,m,ModelConfig(layers=3,width=16,heads=2,context=8,vocab=41),
        TrainConfig(variant=f,seed=1001,lr=.001,nominal_tokens=80,batch=2,context=8),
        RuntimeConfig(precision='bf16',micro_batch=2,output_chunk=7),source='CPU-fixture',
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


@pytest.mark.parametrize('idx',range(6))
def test_production_uses_qualified_loop_and_full_restore(idx,tmp_path):
    i=identity(idx);fn=r.training_function()
    assert fn is r.training.run_training
    fn(tmp_path/'continuous',i,Data(),Data('dev'),diagnostic_windows=2)
    with pytest.raises(KeyboardInterrupt):fn(tmp_path/'resume',i,Data(),Data('dev'),fixture_interrupt_after=2,diagnostic_windows=2)
    result=fn(tmp_path/'resume',i,Data(),Data('dev'),resume=True,diagnostic_windows=2)
    a,b=load_checkpoint(tmp_path/'continuous/final.pt'),load_checkpoint(tmp_path/'resume/final.pt')
    for k in ('model','optimizer','rng','data','scheduler','opening','diagnostics_done'):eq(a[k],b[k])
    assert b['format']==r.FORMAT and result['complete_model_optimizer_rng_cursor'] and result['diagnostics_done']==[0,1,3,5]
    with pytest.raises(FileExistsError):fn(tmp_path/'resume',i,Data(),Data('dev'),diagnostic_windows=2)


@pytest.mark.parametrize('idx',range(6))
def test_exact_qualified_contract_and_no_allocator_override(idx,monkeypatch):
    contract=r.contract(idx)
    assert contract['condition']==list(CONDITIONS[idx]) and contract['qualified_runner']==c.SCIENCE
    assert contract['operations_source']==r.manifest()['sha256'] and not contract['SA1_SA2_F1_inherited']
    for k in r.ENV_KEYS:monkeypatch.delenv(k,raising=False)
    r.require_environment(idx);assert r.environment_for(idx,{'TEST':'1'})=={'TEST':'1'}
    with pytest.raises(RuntimeError):r.environment_for(idx,{'PYTORCH_ALLOC_CONF':'backend:cudaMallocAsync'})
    monkeypatch.setenv('PYTORCH_NO_CUDA_MEMORY_CACHING','1')
    with pytest.raises(RuntimeError):r.require_environment(idx)


def test_cuda_construction_requires_real_approval():
    r.APPROVED=None
    with pytest.raises(RuntimeError,match='authorization'):r.build_model(identity(0),'cuda')


def test_original_clock_290_includes_idle_and_reserve():
    a={'approved':True,'human_authorization':'User approved last18','cap_hours':290,'clock_reset':False,'idle_exclusions':False,
       'F1_hours_transferred':0,'original_clock_sha256':c.CLOCK,'original_anchor':c.ANCHOR}
    now=lambda:datetime.fromisoformat('2026-10-11T05:24:11.139456+00:00')
    g=c.Budget(Path('.'),a,'sha',{'start':c.ANCHOR},c.CLOCK,now=now,monotonic=lambda:100)
    assert g.remaining_seconds()==50*3600
    g.check(reserve_seconds=49*3600)
    with pytest.raises(RuntimeError):g.check(reserve_seconds=51*3600)
    for k,v in [('cap_hours',300),('clock_reset',True),('idle_exclusions',True),('F1_hours_transferred',1)]:
        with pytest.raises(RuntimeError):c.Budget(Path('.'),{**a,k:v},'sha',{'start':c.ANCHOR},c.CLOCK,now=now)


def test_complete_cost_and_final_backup_reserve():
    q={'rows':[{'seconds':{k:1 for k in (*c.TRAIN_PARTS,'final_audit','full_dev','backup')}} for _ in range(18)]}
    assert c.remaining_cost(q,0,0,0)==1.25*18*7+4*3600
    assert c.remaining_cost(q,18,18,18)==1.25*18+4*3600
    with pytest.raises(RuntimeError):c.remaining_cost(q,1,2,0)


def test_child_failure_preserved_no_second_launch(tmp_path):
    child=tmp_path/'fail.py';marker=tmp_path/'attempt'
    child.write_text('from pathlib import Path\nPath('+repr(str(marker))+').open("x").close()\nraise SystemExit(3)\n')
    class Guard:
        def check(self):pass
    with pytest.raises(RuntimeError):c.supervise([sys.executable,str(child)],os.environ.copy(),tmp_path,tmp_path/'job',Guard(),10)
    assert json.loads((tmp_path/'job/stop.json').read_text())['returncode']==3
    with pytest.raises(FileExistsError):c.supervise([sys.executable,str(child)],os.environ.copy(),tmp_path,tmp_path/'job',Guard(),10)


def test_162_report_preserves144_and_nine_paired_effects():
    rows=[{**x,'ce':n/1000+x['seed']/100000,'numeric_status':'numerical_failure' if n%2 else 'passed'} for n,x in enumerate(report.combined_order())]
    old={'rows':copy.deepcopy(rows[:144]),'cells':{},'paired_contrasts':{'preserved':17}}
    index={(x['condition'],x['seed']):x['ce'] for x in rows}
    for condition in dict.fromkeys(x['condition'] for x in rows[:144]):old['cells'][condition]=report.summary([index[condition,s] for s in report.SEEDS])
    cells,effects=report.aggregate(rows,old)
    assert len(cells)==54 and effects['accepted144_unchanged']==old['paired_contrasts'] and len(effects['R7_readout'])==9
    for n,v in old['cells'].items():assert cells[n]==v
    for v in effects['R7_readout'].values():
        for s in report.SEEDS:assert v['by_seed'][str(s)]==sum(w*index[k,s] for k,w in v['weights'].items())
    wrong=copy.deepcopy(rows);wrong[0]['numeric_status']='erased'
    with pytest.raises(RuntimeError):report.aggregate(wrong,old)
    with pytest.raises(RuntimeError):report.aggregate(rows[:-1],old)


def test_original_numeric_failure_still_blocks_all_scores(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'result_complete',lambda *a,**k:{'identity_sha256':'id','final_sha256':'final'})
    row=c.run_order()[0];path=tmp_path/'audits'/c.key(row)/'result.json'
    write_json(path,{'status':'numerical_failure','numeric_passed':False,'non_CE_hard_checks_passed':True})
    with pytest.raises(RuntimeError,match='Final numerical'):c.admission(tmp_path,{})


@pytest.mark.parametrize('idx',range(6))
def test_no_changed_source_or_trimmed_shape_identity(idx):
    i=identity(idx);wrong=copy.deepcopy(i)
    wrong['intervention']['method']['terminal_pruning']['ffn_output_slots']=[0,1,2,3]
    wrong['sha256']=digest({k:v for k,v in wrong.items() if k!='sha256'})
    with pytest.raises(RuntimeError):r.validate_identity(wrong)
