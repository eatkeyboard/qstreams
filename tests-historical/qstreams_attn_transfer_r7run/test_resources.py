import copy
from datetime import datetime,timezone,timedelta
from pathlib import Path
import subprocess
from types import SimpleNamespace
import pytest
from qstreams_attn_transfer_r7run import resources as res
from qstreams_attn_transfer_r7run import qualification as qual
from qstreams_attn_transfer_r7run.identity import file_sha,protocol_lineage,ANCHOR,source_manifest,ORIGINAL_SOURCE
from qstreams_attn_transfer_r7run.storage import write_json,read_json,writer
from qstreams_attn_transfer_r7run.plan import qualification_plan,common_runtime,complete_quote,storage_estimate,LIMITS
from qstreams_attn_transfer_r7run.catalog import CONDITIONS,run_order


def authorization(tmp,monkeypatch):
    acceptance=tmp/'accepted.json';clock=tmp/'old-clock.json';auth_path=tmp/'auth.json'
    write_json(acceptance,{'delivery_complete':True,'scope':{'total_runs':144}})
    # A synthetic old clock exercises the exact immutable-clock binding.
    write_json(clock,{'start':ANCHOR,'old_cap':6,'original_bytes_preserved':True})
    monkeypatch.setattr(res,'ACCEPTANCE_SHA',file_sha(acceptance))
    monkeypatch.setattr(res,'CLOCK_SHA',file_sha(clock))
    monkeypatch.setattr(res,'verify_acceptance',lambda p,s: None if file_sha(Path(p))==s else (_ for _ in ()).throw(RuntimeError('acceptance changed')))
    now=datetime.now(timezone.utc)
    elapsed=(now-datetime.fromisoformat(ANCHOR.replace('Z','+00:00'))).total_seconds()/3600
    auth={'project':'qstreams-attn-transfer-r7','phase':'qualification','approved':True,
        'human_authorization':'SYNTHETIC CPU FIXTURE; NOT A REAL APPROVAL','source':'fixture','plan_sha256':'plan',
        'protocol_lineage':protocol_lineage(),'F1_hours_transferred':0,'SA1_inherited':False,'SA2_inherited':False,
        'allocated_bytes':28*2**30,'reserved_bytes':30*2**30,
        'accepted144_acceptance_path':str(acceptance),'accepted144_acceptance_sha256':file_sha(acceptance),
        'original_clock_path':str(clock),'original_clock_sha256':file_sha(clock),
        'cap_hours':290,'phase_cap_hours':6,'phase_start':(now-timedelta(minutes=2)).isoformat()}
    write_json(auth_path,auth)
    return auth_path,auth,clock


@pytest.mark.parametrize('change',['approval','source','cap','window','clock','start','future','SA1','protocol','human','phase','expired','nan'])
def test_auth_clock_resources_fail_closed(tmp_path,monkeypatch,change):
    path,auth,clock=authorization(tmp_path,monkeypatch)
    if change=='approval':auth['approved']=False
    elif change=='source':auth['source']='wrong'
    elif change=='cap':auth['cap_hours']=190
    elif change=='window':auth['phase_cap_hours']=16
    elif change=='clock':write_json(clock,{'start':ANCHOR,'modified':True})
    elif change=='start':auth['phase_start']='2026-09-01T00:00:00+00:00'
    elif change=='future':auth['phase_start']=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
    elif change=='SA1':auth['SA1_inherited']=True
    elif change=='protocol':auth['protocol_lineage'].pop(next(iter(auth['protocol_lineage'])))
    elif change=='human':auth['human_authorization']=''
    elif change=='phase':auth['phase']='train'
    elif change=='expired':auth['phase_start']=(datetime.now(timezone.utc)-timedelta(hours=16)).isoformat()
    elif change=='nan':auth['cap_hours']='NaN'
    write_json(path,auth)
    with pytest.raises(RuntimeError):res.ResourceGuard(tmp_path,path,file_sha(path),source='fixture',plan_sha='plan',phase='qualification')


def test_window_and_total_both_bound_without_clock_write(tmp_path,monkeypatch):
    path,auth,clock=authorization(tmp_path,monkeypatch);before=clock.read_bytes()
    guard=res.ResourceGuard(tmp_path,path,file_sha(path),source='fixture',plan_sha='plan',phase='qualification')
    assert 5*3600<guard.remaining_seconds()<6*3600
    guard.check(reserve_seconds=5*3600)
    with pytest.raises(RuntimeError):guard.check(reserve_seconds=6*3600)
    assert clock.read_bytes()==before
    assert not (tmp_path/'qualification-clock.json').exists()


def test_no_authorization_never_reaches_gpu(tmp_path,monkeypatch):
    called=[];monkeypatch.setattr(qual,'require_gpu',lambda:called.append('GPU'))
    with pytest.raises(FileNotFoundError):qual.run_candidate(tmp_path,tmp_path/'absent.json','none',tmp_path/'data.json',0)
    assert called==[]


def test_one_writer_no_concurrent_parent(tmp_path):
    with writer(tmp_path,'qualification'):
        with pytest.raises(FileExistsError):
            with writer(tmp_path,'qualification'):pass
    assert not (tmp_path/'writer.lock').exists()


def receipts():
    return [{'family':f,'mode':m,'micro_batch':32,'status':'passed','seconds_per_step_repeats':[.2,.3,.25],
        'dev_prefix_seconds':30.,'full_dev_seconds':240.,'checkpoint_seconds':.5,'diagnostic_seconds':1.,
        'audit_seconds':60.,'final_bytes':300000000} for f,m in CONDITIONS]


@pytest.mark.parametrize('change',['missing','duplicate','micro','fail','bad_repeat','short_repeat'])
def test_qualification_needs_exact_all15(change):
    r=receipts()
    if change=='missing':r.pop()
    if change=='duplicate':r[-1]=copy.deepcopy(r[0])
    if change=='micro':r[-1]['micro_batch']=16
    if change=='fail':r[-1]['status']='finite_numerical_failure'
    if change=='bad_repeat':r[-1]['seconds_per_step_repeats'][0]=float('inf')
    if change=='short_repeat':r[-1]['seconds_per_step_repeats'].pop()
    with pytest.raises(RuntimeError):common_runtime(r)


def test_complete45_quote_and_original99_prefix():
    from qstreams_attn_transfer_r7.config import combined_order
    from qstreams_attn_transfer.config import run_order as original
    assert combined_order()[:99]==original() and combined_order()[144:]==run_order()
    r=receipts();q=complete_quote(r,165.,2e-7)
    each=9155*.3+11*30+11*.5+4+60+240+300000000*2e-7
    assert q['raw_remaining_hours']==pytest.approx(18*each/3600)
    assert q['required_total_cap_hours']==pytest.approx(165+1.25*18*each/3600+4)
    assert len(q['rows'])==18 and q['accepted144_remaining_cost']==0
    assert q['targets']==5399838720 and not q['resource_authorized']
    del r[0]['full_dev_seconds']
    with pytest.raises((KeyError,ValueError)):complete_quote(r,165.,2e-7)


def test_plan_watchdogs_scope_and_storage_bound():
    p=qualification_plan();assert len(p['jobs'])==6 and len(p['production_runs'])==18
    assert p['per_job_wall_limit_seconds']==600 and p['full_dev_wall_limit_seconds']==2400
    assert p['worst_case_worker_hours']==5 and p['proposed_phase_hours']==6
    assert p['limits']['allocated_bytes']==28*2**30 and p['limits']['reserved_bytes']==30*2**30
    assert not p['SA1_SA2_CE1_EA1_inherited'] and not p['training_auto_launch']
    s=storage_estimate();assert s['cloud_all_new_required_bytes']>s['local_final_backup_required_bytes']>s['qualification_required_bytes']
    assert source_manifest()['preserved_source93']==ORIGINAL_SOURCE


def test_controller_exact_jobs_and_distinct_watchdogs(tmp_path,monkeypatch):
    guard=SimpleNamespace(check=lambda:None,remaining_seconds=lambda:50000,cap_hours=290,global_root=tmp_path/'shared',
        start=datetime.fromisoformat(ANCHOR.replace('Z','+00:00')))
    monkeypatch.setattr(qual,'_guard',lambda *args:guard)
    calls=[];rows=receipts()
    def run(command,timeout,**kwargs):
        action=command[4];i=int(command[-1]);job=qualification_plan()['jobs'][i]
        path=tmp_path/'qualification'/job['job_key'];path.mkdir(parents=True,exist_ok=True)
        calls.append((action,i,timeout))
        if action=='_candidate':write_json(path/'result.json',rows[i],exclusive=True)
        else:write_json(path/'full-dev-cost.json',{'seconds':240},exclusive=True)
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(qual.subprocess,'run',run)
    result=qual.run_suite(tmp_path,tmp_path/'auth','sha',tmp_path/'data')
    assert len(calls)==12 and all(t==600 for _,_,t in calls[:6]) and all(t==2400 for _,_,t in calls[6:])
    assert result['status']=='qualification_and_measured_cost_inputs_complete'
    assert not result['production_launch_authorized'] and not (tmp_path/'writer.lock').exists()
    with pytest.raises(FileExistsError):qual.run_suite(tmp_path,tmp_path/'auth','sha',tmp_path/'data')


def test_controller_timeout_preserves_and_no_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(qual,'_guard',lambda *args:SimpleNamespace(check=lambda:None,remaining_seconds=lambda:50000,global_root=tmp_path/'shared'))
    calls=[]
    def timeout(command,**kwargs):calls.append(command);raise subprocess.TimeoutExpired(command,600)
    monkeypatch.setattr(qual.subprocess,'run',timeout)
    with pytest.raises(RuntimeError):qual.run_suite(tmp_path,tmp_path/'auth','sha',tmp_path/'data')
    assert len(calls)==1 and read_json(tmp_path/'qualification-stop.json')['reason']=='watchdog_timeout'
    assert not (tmp_path/'writer.lock').exists()


@pytest.mark.parametrize('change',['micro','order','data','authorization','quote','coverage','memory','SA1','lineage'])
def test_production_freeze_rejects_changed_binding(change):
    from qstreams_attn_transfer_r7run.freeze import validate_freeze
    from qstreams_attn_transfer_r7run.identity import make_identity,ACCEPTANCE_SHA
    from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig
    i=make_identity('HC','qkv_o_full_ffn_lora_main',ModelConfig(layers=16),
        TrainConfig(variant='HC',seed=1001,lr=.001,nominal_tokens=299991040),RuntimeConfig(micro_batch=32),
        source='source',data={'binding_file_sha256':'data'},environment={'gpu':'CPU fixture binding only'},
        phase='train',authorization='auth',freeze='freeze')
    r=receipts();q=complete_quote(r,165.,2e-7)
    v={'schema':'at1-r7-production-freeze-v1','protocol_lineage':protocol_lineage(),
        'accepted144_acceptance_sha256':ACCEPTANCE_SHA,'source':'source','run_order':run_order(),
        'authorization_sha256':'auth','plan_sha256':qualification_plan()['sha256'],
        'data_binding_file_sha256':'data','allocated_bytes':28*2**30,'reserved_bytes':30*2**30,
        'micro_batch':32,'SA1_inherited':False,'SA2_inherited':False,'cap_hours':290,'qualification_receipts':r,'complete_quote':q,
        'source_bound_CPU_passed':True,'all_final_audits_before_final_dev':True,
        'storage_coverage_passed':True,'resource_coverage_passed':True}
    guard=SimpleNamespace(source='source',authorization='auth',cap_hours=300)
    validate_freeze(v,i,guard)
    if change=='micro':v['micro_batch']=16
    if change=='order':v['run_order'].reverse()
    if change=='data':v['data_binding_file_sha256']='other'
    if change=='authorization':v['authorization_sha256']='no'
    if change=='quote':v['complete_quote']['required_total_cap_hours']=0
    if change=='coverage':v['storage_coverage_passed']=False
    if change=='memory':v['reserved_bytes']=32*2**30
    if change=='SA1':v['SA1_inherited']=True
    if change=='lineage':v['protocol_lineage']={}
    with pytest.raises(RuntimeError):validate_freeze(v,i,guard)


@pytest.mark.parametrize('change',['compiled','precision','head','determinism','train','prefill','cache'])
def test_actual_backend_required_not_guessed(change):
    from qstreams_attn_transfer_r7run.numerical import verify_backend
    common={'compiled':False,'precision':'bf16','head_precision':'fp32','deterministic':True}
    r={'training':{**common,'operators':['aten::_scaled_dot_product_flash_attention','aten::_scaled_dot_product_flash_attention_backward']},
       'inference':{**common,'operators':{'prefill':['aten::_scaled_dot_product_flash_attention'],
           'cached_decode':['aten::_scaled_dot_product_efficient_attention']}}}
    verify_backend(r)
    if change=='compiled':r['training']['compiled']=True
    if change=='precision':r['training']['precision']='fp32'
    if change=='head':r['inference']['head_precision']='bf16'
    if change=='determinism':r['training']['deterministic']=False
    if change=='train':r['training']['operators']=[]
    if change=='prefill':r['inference']['operators']['prefill']=[]
    if change=='cache':r['inference']['operators']['cached_decode']=['math']
    with pytest.raises(RuntimeError):verify_backend(r)
