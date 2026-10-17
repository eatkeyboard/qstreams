from dataclasses import asdict
import copy
import json
import os
from pathlib import Path
import pytest

from qstreams_v2_32.artifacts import atomic_json,read_json,file_hash
from qstreams_v2_32.config import CONDITIONS,FORMAL_TOKENS,VERSION,digest,formal_order
from qstreams_v2_32_formal_f1 import resource as r
from qstreams_v2_32_formal_f1.policy import POLICY


def fixture(root,monkeypatch):
    ident={'source':POLICY['science'],'protocol':POLICY['protocol']}
    monkeypatch.setattr(r,'identity',lambda p:ident)
    monkeypatch.setattr(r,'authorization',lambda p:{'pinned_evidence':{'accepted':'abc'}})
    dev={'conditions':{c.key:{'checkpoint_sha256':c.key,'audit_file':c.key+'.json',
            'runtime':{'compiled':c.key not in ('L32_HC','L32_MHC','L32_F_G_bal')},'lr':.001} for c in CONDITIONS}}
    q={'sha256':'quote','identity':ident,'development_sha256':digest(dev),'rows':[{'condition':c.key,**dev['conditions'][c.key]} for c in CONDITIONS]}
    monkeypatch.setattr(r,'complete_quote',lambda p:q)
    monkeypatch.setattr(r,'data_stat_check',lambda p:None)
    from qstreams_v2_32 import full_numerical
    def audit(path):
        c=next(c for c in CONDITIONS if c.key==path.stem)
        return {'numerical_status':'failed','hard_checks_passed':True,'identity':{
            'checkpoint':{'condition':c.key,'seed':19,'sha256':c.key},
            'model_config':asdict(c.model_config()),'runtime':dev['conditions'][c.key]['runtime']}}
    monkeypatch.setattr(full_numerical,'verify_audit_receipt',audit)
    atomic_json(root/'development/result.json',dev)
    atomic_json(root/'formal-authorization-f1.json',{'authorized':True})
    return dev,q


def test_fixed_order_targets_and_depth():
    order=formal_order();assert len(order)==39 and len({(r['condition'],r['seed']) for r in order})==39
    assert FORMAL_TOKENS==POLICY['targets']==30517*32768
    assert POLICY['depth_steps']==[0,3052,15259,30517]
    assert POLICY['allocation_hours']==200 and not POLICY['automatic_retry'] and not POLICY['automatic_fallback']


def test_freeze_preserves_finite_failures_and_exact_runtime(tmp_path,monkeypatch):
    dev,q=fixture(tmp_path,monkeypatch);f=r.approve_and_freeze(tmp_path)
    assert f['conditions']==dev['conditions'] and f['order']==formal_order()
    assert read_json(tmp_path/'formal-approval.json')['hours']==200
    assert r.require_frozen(tmp_path)==f
    assert not (tmp_path/'formal-ledger.json').exists()
    with pytest.raises(FileExistsError):r.approve_and_freeze(tmp_path)


@pytest.mark.parametrize('field,value',[('lr',.0006),('runtime',{'compiled':'changed'}),('checkpoint_sha256','different')])
def test_freeze_rejects_quote_identity_drift(tmp_path,monkeypatch,field,value):
    dev,q=fixture(tmp_path,monkeypatch)
    q['rows'][0][field]=value
    with pytest.raises(RuntimeError):r.approve_and_freeze(tmp_path)


@pytest.mark.parametrize('field,value',[('steps',30516),('operations_source','bad'),('order',[]),('formal_entry',{})])
def test_freeze_content_tamper_rejected(tmp_path,monkeypatch,field,value):
    fixture(tmp_path,monkeypatch);r.approve_and_freeze(tmp_path)
    f=read_json(tmp_path/'freeze.json');f[field]=value;atomic_json(tmp_path/'freeze.json',f)
    with pytest.raises(RuntimeError):r.require_frozen(tmp_path)


def test_clock_one_start_no_old_ledger_write_and_partial_anchor_fail_closed(tmp_path,monkeypatch):
    fixture(tmp_path,monkeypatch);r.approve_and_freeze(tmp_path)
    historical={'old':'exact bytes'};atomic_json(tmp_path/'development-ledger.json',historical)
    before=(tmp_path/'development-ledger.json').read_bytes()
    monkeypatch.setattr(r,'development_at',lambda p,t:{'at':t,'used_hours':34})
    atomic_json(tmp_path/'writer.lock',{'pid':os.getpid()})
    first=r.start_formal(tmp_path)
    r.verify_clock(tmp_path,first)
    assert first['allocation_hours']==200 and len(first['sessions'])==1
    assert first==r.start_formal(tmp_path)
    assert before==(tmp_path/'development-ledger.json').read_bytes()
    (tmp_path/'formal-ledger.json').unlink()
    with pytest.raises(RuntimeError,match='Partially committed'):r.start_formal(tmp_path)


@pytest.mark.parametrize('case',['foreign_owner','dev_cap','mutated_session','mutated_cap'])
def test_clock_guards(tmp_path,monkeypatch,case):
    fixture(tmp_path,monkeypatch);r.approve_and_freeze(tmp_path)
    monkeypatch.setattr(r,'development_at',lambda p,t:{'at':t,'used_hours':43 if case=='dev_cap' else 34})
    atomic_json(tmp_path/'writer.lock',{'pid':-1 if case=='foreign_owner' else os.getpid()})
    if case in ('foreign_owner','dev_cap'):
        with pytest.raises(RuntimeError):r.start_formal(tmp_path)
        assert not (tmp_path/'formal-ledger.json').exists()
    else:
        v=r.start_formal(tmp_path)
        if case=='mutated_session':v['sessions'][0]['start']='2026-01-01T00:00:00+00:00'
        else:v['allocation_hours']=201
        atomic_json(tmp_path/'formal-ledger.json',v)
        with pytest.raises(RuntimeError):r.start_formal(tmp_path)
        with pytest.raises(RuntimeError):r.verify_clock(tmp_path,v)


def test_cost_complete_components_and_closing_disjoint():
    rows=[{'condition':c.key,'train_seconds':3.,'periodic_seconds':6.,'setup_seconds':9.,'diagnostic_seconds':12.,'audit_seconds':900.} for c in CONDITIONS]
    q={'rows':rows};order=formal_order()
    assert r.remaining_training_seconds(q,order)==390
    assert r.remaining_training_seconds(q,order[1:])==380
    assert r.remaining_training_seconds(q,[])==0


def test_sealed_inputs_stat_only_no_body_read(tmp_path,monkeypatch):
    p=tmp_path/'sealed.bin';p.write_bytes(b'abc');s=p.stat()
    atomic_json(tmp_path/'formal-input-stats-f1.json',{'files':{str(p):{'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}}})
    monkeypatch.setattr(r,'file_hash',lambda p:(_ for _ in ()).throw(AssertionError('body read')))
    r.data_stat_check(tmp_path)
    p.write_bytes(b'abcd')
    with pytest.raises(RuntimeError):r.data_stat_check(tmp_path)


def test_child_proxy_changes_only_scientific_worker(monkeypatch):
    from qstreams_v2_32_formal_f1.entry import ChildProxy
    import subprocess
    seen=[];monkeypatch.setattr(subprocess,'Popen',lambda args,**kw:seen.append(args))
    ChildProxy().Popen(['python','-m','qstreams_v2_32','_worker','job'])
    ChildProxy().Popen(['python','-m','pytest'])
    assert seen==[['python','-m','qstreams_v2_32_formal_f1','_worker','job'],['python','-m','pytest']]


@pytest.mark.parametrize('mode',['validate','audit','evaluate','inference','gate-diagnostic'])
def test_nontraining_formal_dispatch_uses_closing_budget(tmp_path,monkeypatch,mode):
    from qstreams_v2_32_formal_f1 import operations as o
    monkeypatch.setattr(r,'require_frozen',lambda p:{})
    phases=[]
    class Stop(Exception):pass
    class Ledger:
        def __init__(self,*a):pass
        def check(self,phase):phases.append(phase);raise Stop
    monkeypatch.setattr(o,'Ledger',Ledger)
    with pytest.raises(Stop):o.dispatch(tmp_path,{'phase':'formal','mode':mode,'condition':'L32_B'})
    assert phases==['evaluate']


@pytest.mark.parametrize('mode',['profile','overhead','develop'])
def test_formal_worker_cannot_rerun_development(tmp_path,monkeypatch,mode):
    from qstreams_v2_32_formal_f1 import operations as o
    monkeypatch.setattr(r,'require_frozen',lambda p:{})
    with pytest.raises(PermissionError):o.dispatch(tmp_path,{'phase':'formal','mode':mode})


def test_training_dispatch_uses_measured_callback_and_complete_state(tmp_path,monkeypatch):
    from qstreams_v2_32_formal_f1 import operations as o
    monkeypatch.setattr(r,'require_frozen',lambda p:{})
    class Ledger:
        def __init__(self,*a):pass
        def check(self,phase):assert phase=='train'
    monkeypatch.setattr(o,'Ledger',Ledger);monkeypatch.setattr(o,'configure_numerics',lambda *a:None)
    monkeypatch.setattr(o,'TokenDataset',lambda *a:'fixed dev');sentinel=object()
    def callback(data,**kwargs):
        assert data=='fixed dev' and kwargs['snapshot_kind']=='formal_training';return sentinel
    monkeypatch.setattr(o,'training_callback',callback)
    monkeypatch.setattr(o,'run_training',lambda *a,**kw:kw)
    v=o.dispatch(tmp_path,{'phase':'formal','mode':'train','condition':'L32_B','runtime':{},'seed':1001,
       'run_directory':'formal/1001-L32_B','lr':.001,'tokens':999981056})
    assert v['mechanism'] is sentinel and not v['model_only_final'] and not v['branch_check']


def test_unauthorized_and_wrong_source_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'identity',lambda p:{'source':POLICY['science']})
    v={'authorized':True,'hours':200,'policy':POLICY,'runtime_source':r.manifest()['sha256'],'identity':{'source':POLICY['science']},'pinned_evidence':{}}
    atomic_json(tmp_path/'formal-authorization-f1.json',v)
    monkeypatch.setenv('QSTREAMS_FORMAL_F1_AUTH_SHA',file_hash(tmp_path/'formal-authorization-f1.json'))
    monkeypatch.setenv('QSTREAMS_FORMAL_F1_SOURCE_SHA',r.manifest()['sha256'])
    assert r.authorization(tmp_path)==v
    monkeypatch.setenv('QSTREAMS_FORMAL_F1_SOURCE_SHA','bad')
    with pytest.raises(PermissionError):r.authorization(tmp_path)
