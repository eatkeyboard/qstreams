from datetime import datetime,timezone,timedelta
from pathlib import Path
import sqlite3
import pytest
from qstreams_v2_32.artifacts import atomic_json,read_json,file_hash
from qstreams_v2_32.config import CONDITIONS,LEARNING_RATES,digest
from qstreams_v2_32.budget import Ledger,start_development,Deadline
from qstreams_v2_32.holdout import exclusion_index,build_holdout,verify_holdout,HoldoutDataset
from qstreams_v2_32.data import Document,normalized_hash
from qstreams_v2_32.workflow import select_learning_rates,require_frozen
from qstreams_v2_32.full_numerical import selected_cases,audit_cases,component_outcome
from qstreams_v2_32.profiling import choose

def test_lr_qualification_and_tie():
    rows={}
    for c in CONDITIONS:
        for lr in LEARNING_RATES:
            rows[c.key,lr]={'status':'complete','nonfinite_events':0,'branch_opening_passed':True,
                           'initial_dev':{'ce':7},'final_dev':{'ce':4.0 if lr==3e-4 else 3.99995}}
    selected=select_learning_rates(rows)
    assert set(selected['selected'].values())=={3e-4}
    rows['L32_GR',3e-4]['nonfinite_events']=1
    assert select_learning_rates(rows)['selected']['L32_GR']==6e-4
    for lr in LEARNING_RATES: rows['L16_F_I_bal',lr]['branch_opening_passed']=False
    with pytest.raises(RuntimeError,match='No qualified'):select_learning_rates(rows)

def test_ledger_and_sealed_formal(tmp_path):
    with pytest.raises((FileNotFoundError,PermissionError)):require_frozen(tmp_path)
    start=(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat()
    start_development(tmp_path,start=start,evidence='unit fixture')
    ledger=Ledger(tmp_path);s=ledger.summary()
    assert 1<=s['used_hours']<1.01 and 34.99<s['remaining_hours']<=35
    with pytest.raises(FileExistsError):start_development(tmp_path,start=start,evidence='reset rejected')
    with pytest.raises(Deadline):ledger.affordability(36*3600)
    with pytest.raises((FileNotFoundError,PermissionError)):HoldoutDataset(tmp_path)

def test_holdout_excludes_history_and_normalized_duplicates(tmp_path):
    index=tmp_path/'history.sqlite';db=sqlite3.connect(index)
    db.execute('CREATE TABLE docs(hash TEXT PRIMARY KEY)');db.execute('INSERT INTO docs VALUES(?)',(normalized_hash('old text'),));db.commit();db.close()
    manifest={'document_index_sha256':file_hash(index)};manifest['sha256']=digest(manifest)
    mp=tmp_path/'history.json';atomic_json(mp,manifest)
    catalog={'indices':[{'id':'history','index':str(index),'index_sha256':file_hash(index),
                         'manifest':str(mp),'manifest_file_sha256':file_hash(mp)}]}
    with pytest.raises(RuntimeError,match='coverage'):exclusion_index(tmp_path/'bad.sqlite',catalog)
    ex=tmp_path/'excluded.sqlite';exclusion_index(ex,catalog,fixtures=True)
    calls=[]
    def encode(text):calls.append(text);return [3,4,5]
    documents=[Document(t,'source',i) for i,t in enumerate([' old\ntext ','e\u0301 alpha','é  alpha','new beta'])]
    m=build_holdout(tmp_path/'new',documents,encode,ex,provenance={'fixture':True},targets=7)
    assert calls==['e\u0301 alpha','new beta'] and m['excluded']==1 and m['duplicates']==1
    assert verify_holdout(tmp_path/'new',ex)==m
    shard=tmp_path/'new/holdout'/m['splits']['holdout']['shards'][0]['file']
    with shard.open('r+b') as f:f.write(b'\xff\xff')
    with pytest.raises(RuntimeError,match='corrupted'):verify_holdout(tmp_path/'new',ex)

def test_tier_and_hard_numerical_separation():
    assert len(audit_cases())==7
    assert selected_cases('development',{})==audit_cases()
    assert selected_cases('final',{'seed':1001})==audit_cases()
    assert selected_cases('final',{'seed':2002})=={'effective_batch_0','prefix_CE','caches'}
    with pytest.raises(ValueError):selected_cases('final',{'seed':111})
    assert component_outcome('effective_batch_0',{'gradients':{'passed':False}})==(True,False)
    with pytest.raises(FloatingPointError):component_outcome('effective_batch_0',{'bad':float('nan')})

def test_execution_choice_tie():
    def row(compiled,micro,seconds,memory):
        return {'status':'complete','runtime':{'compiled':compiled,'micro_batch':micro},
                'mean_step_seconds':seconds,'peak_allocated_bytes':memory}
    a,b,c=row(True,32,1,1000),row(False,16,1.005,1000),row(False,8,1.006,1000)
    assert choose([a,b,c]) is c
    assert choose([a,row(False,8,1.02,100)]) is a
