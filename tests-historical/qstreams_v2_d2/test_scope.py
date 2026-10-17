from dataclasses import asdict
import copy
import pytest
from qstreams_v2.config import CONDITIONS
from qstreams_v2_d2.install import valid_auth,digest,BASE_SOURCE,LEDGER_SHA,guard_commands,inherited_checkpoint_ok

def authorization():
    a={'version':'qstreams-v2-d2','development_cap_hours':36,'formal_authorized':False,
       'base_source':BASE_SOURCE,'physical_ledger_sha256':LEDGER_SHA,
       'user_authorization':'Fix the bug and exclude this stopped interval',
       'pause_start':'2026-09-21T14:12:10.841942+00:00',
       'physical_start':'2026-09-21T06:26:00+00:00','mhc_execution':'original_eager'}
    a['sha256']=digest(a);return a

def test_authorization():assert valid_auth(authorization())

@pytest.mark.parametrize('key,value',[('development_cap_hours',60),('formal_authorized',True),
    ('base_source','unknown'),('physical_ledger_sha256','changed'),('mhc_execution','probe'),
    ('pause_start','2026-09-21T15:00:00+00:00'),('physical_start','2026-09-22T00:00:00+00:00')])
def test_reject_wrong_scope_even_if_rehashed(key,value):
    a=authorization();a[key]=value;a.pop('sha256');a['sha256']=digest(a)
    with pytest.raises(RuntimeError):valid_auth(a)

@pytest.mark.parametrize('cmd',['approve-formal','freeze','train','evaluate','start-development-clock','bind-data','prepare-holdout','recover-locks'])
def test_formal_and_data_mutation_closed(cmd):
    with pytest.raises(PermissionError):guard_commands(['--root','somewhere',cmd])

@pytest.mark.parametrize('cmd',['develop','status','quote','package','_worker'])
def test_development_entry_open(cmd):guard_commands([cmd])

def test_formal_queue_closed():
    with pytest.raises(PermissionError):guard_commands(['--phase','formal'])

def test_explicit_checkpoint_lineage():
    c=CONDITIONS[0];workflow={'source':'new','protocol':'p','train_dev':'d','holdout':'h','exclusion_index':'e'}
    old={**workflow,'source':BASE_SOURCE}
    s={'identity':{'source':BASE_SOURCE,'protocol':'p','model':asdict(c.model_config()),
                  'train':{'seed':19,'variant':c.variant},'workflow':old},
       '_d2_inherited_checkpoint':{'path':'development/smoke/x/final.pt','sha256':'w'}}
    records={'development/smoke/x/final.pt':{'sha256':'w'}}
    assert inherited_checkpoint_ok(s,c,19,workflow,records)
    for key,value in [('protocol','different'),('source','other')]:
        wrong=copy.deepcopy(s);wrong['identity'][key]=value
        assert not inherited_checkpoint_ok(wrong,c,19,workflow,records)
    assert not inherited_checkpoint_ok(s,c,1001,workflow,records)
    assert not inherited_checkpoint_ok(s,c,19,{**workflow,'holdout':'changed'},records)
    assert not inherited_checkpoint_ok(s,c,19,workflow,{})
