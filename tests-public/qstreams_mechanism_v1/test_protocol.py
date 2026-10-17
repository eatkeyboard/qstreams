from datetime import datetime,timezone,timedelta
import json
import pytest
from qstreams_mechanism_v1.plan import arms,sha,source_files,write_new
from qstreams_mechanism_v1.guards import validate_authorization,acquire_lock,release_lock
from qstreams_mechanism_v1.recompute import qualification_gates,summarize_arm

def test_manifest_arms_are_fixed():
    for mode in ('qkv','merged','qkv_o'):
        a=arms(mode)
        assert len(a)==9 and len({x.name for x in a})==9
        assert a[0].kind=='none'
        assert {x.kind for x in a[1:]}==({'write'} if mode=='qkv_o' else {'read'})

@pytest.fixture
def approval(tmp_path):
    p=tmp_path/'plan.json';a=tmp_path/'auth.json';start=datetime(2026,10,12,tzinfo=timezone.utc)
    write_new(p,{'schema':'qstreams-mechanism-v1-plan','source_files':source_files()})
    auth={'approved':True,'human_statement':'explicit fixture approval','approval_evidence':'synthetic fixture',
          'plan_sha256':sha(p),'cap_hours':4,'started_at_utc':start.isoformat(),'phases':['qualify','interventions']}
    write_new(a,auth);return p,a,auth,start

@pytest.mark.parametrize('field,value',(('approved',False),('human_statement',''),('approval_evidence',''),('plan_sha256','bad'),('cap_hours',0),('cap_hours',float('inf')),('phases',[])))
def test_reject_unapproved_changed_or_unbounded(approval,field,value):
    p,a,auth,start=approval;auth[field]=value;a.write_text(json.dumps(auth),encoding='utf-8')
    with pytest.raises(PermissionError):validate_authorization(p,a,'qualify',start+timedelta(minutes=1))

def test_no_clock_reset_future_or_exhausted(approval):
    p,a,auth,start=approval
    for at in (start-timedelta(seconds=1),start+timedelta(hours=4)):
        with pytest.raises(TimeoutError):validate_authorization(p,a,'qualify',at)
    assert validate_authorization(p,a,'qualify',start+timedelta(hours=1))[2]==1

def test_source_change_rejected(approval):
    p,a,auth,start=approval;d=json.loads(p.read_text());d['source_files']={};p.write_text(json.dumps(d))
    auth['plan_sha256']=sha(p);a.write_text(json.dumps(auth))
    with pytest.raises(RuntimeError):validate_authorization(p,a,'qualify',start+timedelta(minutes=1))

def test_no_overwrite_or_foreign_lock_release(tmp_path):
    p=tmp_path/'writer.lock';owner={'pid':1}
    acquire_lock(p,owner)
    with pytest.raises(FileExistsError):acquire_lock(p,{'pid':2})
    with pytest.raises(RuntimeError):release_lock(p,{'pid':2})
    release_lock(p,owner);assert not p.exists()

def test_both_ce_aggregates_not_cancellation():
    rows=[{'window':i,'ce_bf16':3+(-1)**i*.001,'ce_fp32':3,'noop_exact':True,
           'repeat_exact':True,'causal_exact':True,'relative_logits_l2':0} for i in range(8)]
    q={'ce_abs_mean_max':.0005,'ce_mean_abs_max':.0005,'bf16_vs_fp32_relative_logits_max':.01}
    g=qualification_gates(rows,q)
    assert g['ce_abs_mean'] and not g['ce_mean_abs']

def row(i,delta=.1):
    return {'window':i,'status':'ok','ce':3+delta,'baseline_ce':3,'delta_ce':delta,
        'logits_difference_l2':.1,'baseline_logits_l2':3,'logits_max_abs':.01}

def test_cpu_recompute_difference_and_window_failures():
    r=[row(16),row(17)]
    assert summarize_arm(r,[16,17])['delta_ce_mean']==pytest.approx(.1)
    r[1]['delta_ce']=.2
    with pytest.raises(ValueError):summarize_arm(r,[16,17])
    with pytest.raises(ValueError):summarize_arm([row(17),row(16)],[16,17])

def test_undefined_arm_not_partial_positive_result():
    r=[row(16),{'window':17,'status':'undefined_rms','zero_replacement_vectors':1}]
    v=summarize_arm(r,[16,17]);assert v['ce_mean'] is None and v['delta_ce_mean'] is None
    assert v['defined_windows']==1 and v['undefined_windows']==[17]
