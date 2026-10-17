import copy,json,os,sys
from pathlib import Path
from datetime import datetime,timedelta
import pytest
import at1_formal as p
from at1_report import aggregate,summarize,contrasts
from qstreams_attn_transfer.config import FAMILIES,MODES,SEEDS,run_order,TARGETS
from qstreams_attn_transfer.factorial import CELLS,factorial_contrasts
from qstreams_attn_transfer_run.plan import complete_quote,qualification_plan
from qstreams_attn_transfer_run.identity import make_identity,source_manifest,PROTOCOL_SHA
from qstreams_attn_transfer_run.freeze import validate_freeze
from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig

def auth():return {'approved':True,'human_authorization':'go','cap_hours':190,'clock_reset':False,'idle_exclusions':False,'F1_hours_transferred':0,'original_clock_sha256':p.CLOCK,'original_anchor':p.ANCHOR}
def guard(tmp_path,h=18):return p.Budget(tmp_path,auth(),'approved',{'start':p.ANCHOR},p.CLOCK,now=lambda:datetime.fromisoformat(p.ANCHOR)+timedelta(hours=h),monotonic=lambda:0.)

def test_original_clock_after_prior15h(tmp_path):
    g=guard(tmp_path);assert g.elapsed()==18*3600 and g.remaining_seconds()==172*3600
    g.check(reserve_seconds=168.779817915*3600)
    assert list(tmp_path.iterdir())==[]

@pytest.mark.parametrize('field,value',[('approved',False),('human_authorization',''),('cap_hours',15),('cap_hours',191),('clock_reset',True),('idle_exclusions',True),('F1_hours_transferred',1),('original_clock_sha256','other'),('original_anchor','2026-10-02T05:24:11.139456Z')])
def test_no_implicit_resource_changes(tmp_path,field,value):
    a=auth();a[field]=value
    with pytest.raises(RuntimeError):p.Budget(tmp_path,a,'x',{'start':p.ANCHOR},p.CLOCK)

def test_no_reset_when_clock_moves_back(tmp_path):
    start=datetime.fromisoformat(p.ANCHOR);wall=[start+timedelta(hours=189)];mono=[10.]
    g=p.Budget(tmp_path,auth(),'x',{'start':p.ANCHOR},p.CLOCK,now=lambda:wall[0],monotonic=lambda:mono[0])
    wall[0]=start;mono[0]+=3601
    with pytest.raises(RuntimeError):g.check()

@pytest.mark.parametrize('h',[190,191])
def test_cap_hard(tmp_path,h):
    with pytest.raises(RuntimeError):guard(tmp_path,h)

def receipts():
    return [{**j,'status':'passed','seconds_per_step_repeats':[1.,1.1,1.2] if j['micro_batch']==32 else [2.,2.1,2.2],
        'dev_prefix_seconds':3.,'checkpoint_seconds':.2,'diagnostic_seconds':.3,'audit_seconds':4.,'full_dev_seconds':22.,'final_bytes':100} for j in qualification_plan()['jobs']]

def freeze():
    rs=receipts();return {'schema':'at1-production-freeze-r1','protocol_file_sha256':PROTOCOL_SHA,'source':p.SCIENCE,'run_order':run_order(),
        'authorization_sha256':'approved','plan_sha256':p.PLAN,'data_binding_file_sha256':p.DATA,
        'qualification_receipts':rs,'micro_batch':32,'complete_quote':complete_quote(rs,18.,1e-6),'source_bound_CPU_passed':True,
        'all_final_audits_before_final_dev':True,'storage_coverage_passed':True,'resource_coverage_passed':True}

@pytest.mark.parametrize('family',FAMILIES)
@pytest.mark.parametrize('mode',MODES)
def test_all33_frozen_scientific_identities(tmp_path,family,mode):
    identity=make_identity(family,mode,ModelConfig(layers=16),TrainConfig(variant=family,seed=1001,lr=.001,nominal_tokens=TARGETS),RuntimeConfig(micro_batch=32),source=p.SCIENCE,data={'binding_file_sha256':p.DATA},environment={'cpu_identity_only':True},phase='train',authorization='approved',freeze='bound')
    validate_freeze(freeze(),identity,guard(tmp_path))
    assert identity['train']['seed']==1001 and identity['runtime']['compiled'] is False
    assert identity['intervention']['all_weights_from_scratch'] is True
    damaged=copy.deepcopy(identity);damaged['runtime']['micro_batch']=16
    with pytest.raises(RuntimeError):validate_freeze(freeze(),damaged,guard(tmp_path))

def test_quote_remainder_no_idle_exclusion():
    q=complete_quote(receipts(),18.,1e-6)
    assert p.remaining_cost(q,0,0,0)==pytest.approx((q['total_hours_including_qualification']-18)*3600)
    assert p.remaining_cost(q,99,99,99)==pytest.approx(sum(x['seconds']['backup'] for x in q['rows'])*1.25+14400)
    for state in ((0,0,0),(1,0,0),(99,0,0),(99,1,0),(99,99,0),(99,99,1)):
        assert p.remaining_cost(q,*state)>=14400
    with pytest.raises(RuntimeError):p.remaining_cost(q,0,1,0)

def test_backend_complete_exact():
    e={'operators':['FlashForward','FlashBackward'],'precision':'bf16','head_precision':'fp32','deterministic':True,'compiled':False}
    a={**e,'sha256':p.digest(e)};p.compare_backend(a,e,'train')
    for name,new in [('operators',['different']),('head_precision','bf16'),('deterministic',False),('compiled',True)]:
        x={**e,name:new};x['sha256']=p.digest(x)
        with pytest.raises(RuntimeError):p.compare_backend(x,e,'train')

def test_report_seed_factorial_math():
    rows=[]
    for f in FAMILIES:
        for m in MODES:
            bits=next((b for b,n in CELLS.items() if n==m),(0,0,0))
            for si,s in enumerate(SEEDS):rows.append({'family':f,'mode':m,'seed':s,'ce':3.+si*.01+bits[0]*.1+bits[1]*.2+bits[2]*.3})
    cells,effects=aggregate(rows,factorial_contrasts())
    assert len(effects['HC'])==25
    for f in FAMILIES:
        assert cells[f]['base']['sample_sd']==pytest.approx(.01)
        assert effects[f]['mqkv_read']['mean']==pytest.approx(.1)
        assert effects[f]['attention_output_lora']['mean']==pytest.approx(.2)
        assert effects[f]['ffn_down_lora']['mean']==pytest.approx(.3)
        assert effects[f]['mqkv_read*attention_output_lora*ffn_down_lora']['mean']==pytest.approx(0.,abs=1e-14)
    with pytest.raises(RuntimeError):aggregate(rows[:-1],factorial_contrasts())

def test_one_child_complete(tmp_path):
    job=tmp_path/'job';script=tmp_path/'child.py'
    script.write_text("import pathlib,json\np=pathlib.Path(__file__).parent/'job'\n(p/'complete.json').write_text('{}')\n")
    p.supervise([sys.executable,str(script)],os.environ.copy(),tmp_path,job,guard(tmp_path),20)
    assert (job/'complete.json').exists()
    with pytest.raises(FileExistsError):p.supervise([sys.executable,str(script)],os.environ.copy(),tmp_path,job,guard(tmp_path),20)

def test_failed_child_never_retried(tmp_path):
    job=tmp_path/'job';script=tmp_path/'child.py'
    script.write_text("import pathlib,sys\np=pathlib.Path(__file__).parent/'attempts'\np.open('a').write('1')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError):p.supervise([sys.executable,str(script)],os.environ.copy(),tmp_path,job,guard(tmp_path),20)
    assert (tmp_path/'attempts').read_text()=='1' and json.loads((job/'stop.json').read_text())['returncode']==3

def test_timeout_stops_child(tmp_path):
    job=tmp_path/'job'
    with pytest.raises(RuntimeError):p.supervise([sys.executable,'-c','import time;time.sleep(15)'],os.environ.copy(),tmp_path,job,guard(tmp_path),.1)
    assert json.loads((job/'stop.json').read_text())['returncode'] is not None

def test_original55_unmodified():assert source_manifest()['sha256']==p.SCIENCE
