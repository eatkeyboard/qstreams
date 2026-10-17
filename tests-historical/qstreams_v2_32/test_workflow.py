from dataclasses import asdict
import json,math
from pathlib import Path
import numpy as np
import pytest
from qstreams_v2_32.artifacts import atomic_json,read_json,file_hash,source_manifest
from qstreams_v2_32.config import CONDITIONS,SEEDS,FORMAL_TOKENS,RuntimeConfig,digest,protocol,formal_order
from qstreams_v2_32.full_numerical import audit_cases,audit_scope,selected_cases,verify_audit_receipt
from qstreams_v2_32.workflow import (identity,approve_formal,freeze,admit_evaluation,require_evaluation_admission,
                                  formal_directory)

def audit(path,condition,seed=19,kind='development',failed=False):
    selected=selected_cases(kind,{'seed':seed})
    ident={'source':source_manifest()['sha256'],'audit_engine':source_manifest()['sha256'],'execution_revision':'V2',
           'protocol':digest(protocol()),'audit_revision':'V2','scope':audit_scope(),'weights_kind':kind,
           'checkpoint':{'seed':seed,'condition':condition.key,'sha256':'a'*64},'variant':condition.variant,
           'model_config':asdict(condition.model_config()),'runtime':asdict(RuntimeConfig()),'selected_cases':sorted(selected)}
    entries={};failures=[]
    for name in sorted(audit_cases()):
        if name not in selected:entries[name]={'status':'not_run'};continue
        numeric=not(failed and name=='effective_batch_0')
        if name.startswith('precision_stress'):
            value={'fp64_native_vs_explicit':{'strict_passed':True},'explicit32_vs_explicit64':{'passed':True},
                   'fp32_native':{'passed':True},'bf16_execution':{'passed':True}}
        elif name.startswith('effective_batch'):value={'gradients':{'passed':numeric}}
        elif name=='prefix_CE':value={'errors':{'passed':True}}
        else:value={key:{'causality_exact':True,'repeat_exact':True,'history_kv_unchanged':True,
                         'cache':{'token':{'passed':True},'chunk':{'passed':True}}}
                    for key in ('fp64_native','fp32_native','bf16_eager','bf16_execution')}
        state='passed' if numeric else 'numerical_failure'
        part=path.parent/(path.stem+'-parts')/(name+'.json')
        atomic_json(part,{**value,'identity':ident,'hard_checks_passed':True,'numerical_bounds_passed':numeric,'status':state})
        entries[name]={'status':state,'file':part.relative_to(path.parent).as_posix(),'sha256':file_hash(part)}
        if not numeric:failures.append(name)
    receipt={'status':'complete','identity':ident,'hard_checks_passed':True,'checks':entries,'numerical_failures':sorted(failures),
             'numerical_status':'failed' if failures else 'passed' if len(selected)==7 else 'passed_measured'}
    atomic_json(path,receipt);return receipt

def test_numerical_summary_cannot_hide_failed_or_unmeasured(tmp_path):
    p=tmp_path/'audit.json';audit(p,CONDITIONS[0],2002,'final',failed=True)
    assert verify_audit_receipt(p)['numerical_status']=='failed'
    value=read_json(p);value['numerical_status']='passed';atomic_json(p,value)
    with pytest.raises(RuntimeError,match='conceals'):verify_audit_receipt(p)
    value=audit(p,CONDITIONS[0],2002,'final');name=next(k for k,v in value['checks'].items() if v['status']=='not_run')
    value['checks'][name]={'status':'passed'};atomic_json(p,value)
    with pytest.raises(RuntimeError,match='Unselected'):verify_audit_receipt(p)

def test_full_formal_approval_and_evaluation_gate(tmp_path):
    atomic_json(tmp_path/'data/binding.json',{'sha256':'data'})
    atomic_json(tmp_path/'data/new-holdout/manifest.json',{'sha256':'holdout','exclusion_index_sha256':'excluded'})
    science=identity(tmp_path);dev={'status':'complete','conditions':{}}
    for c in CONDITIONS:
        path=tmp_path/'development/audits'/f'{c.key}.json';audit(path,c,failed=c.variant=='HC')
        dev['conditions'][c.key]={'checkpoint_sha256':'a'*64,'audit_file':path.relative_to(tmp_path).as_posix(),
                                 'runtime':asdict(RuntimeConfig())}
    atomic_json(tmp_path/'development/result.json',dev)
    q={'identity':science,'development_sha256':digest(dev),'predicted_formal_hours':12}
    q['sha256']=digest(q);atomic_json(tmp_path/'quote.json',q)
    with pytest.raises(FileNotFoundError):freeze(tmp_path)
    with pytest.raises(ValueError):approve_formal(tmp_path,10,'fixture user approval')
    approve_formal(tmp_path,15,'fixture user explicitly approves measured quote');freeze(tmp_path)
    with pytest.raises(PermissionError):require_evaluation_admission(tmp_path)
    with pytest.raises(FileNotFoundError):admit_evaluation(tmp_path)
    for row in formal_order():
        c=next(c for c in CONDITIONS if c.key==row['condition']);d=formal_directory(tmp_path,row)
        audit(d/'audit.json',c,row['seed'],'final',failed=c.variant=='HC')
        atomic_json(d/'result.json',{'status':'complete','steps':30517,'tokens':FORMAL_TOKENS,'nonfinite_events':0,'final_sha256':'a'*64})
        for name in ('identity.json','backend.json','final.sha256.json'):atomic_json(d/name,{'fixture':True})
    receipt=admit_evaluation(tmp_path);assert receipt['runs']==39 and receipt==require_evaluation_admission(tmp_path)
    p=formal_directory(tmp_path,formal_order()[-1])/'result.json';v=read_json(p);v['steps']=1;atomic_json(p,v)
    with pytest.raises(RuntimeError,match='evidence changed'):require_evaluation_admission(tmp_path)

def test_statistics_primary_holm_and_seed_unit():
    from qstreams_v2_32.report import paired,holm
    a=paired([.02,.021,.019]);b=paired([-.001,.01,.02])
    rows=holm([a,b]);assert a['confirmed_practical_gain'] and not b['confirmed_practical_gain']
    assert len(a['differences'])==3 and a['ci95'][0]<a['mean']<a['ci95'][1]
    with pytest.raises(ValueError):paired(np.ones(8192))

def test_checkpoint_seed_condition_and_data_lineage(tmp_path):
    from qstreams_v2_32.operations import validate_checkpoint_identity
    atomic_json(tmp_path/'data/binding.json',{'sha256':'train-dev'})
    atomic_json(tmp_path/'data/new-holdout/manifest.json',{'sha256':'holdout','exclusion_index_sha256':'excluded'})
    c=CONDITIONS[0]
    value={'identity':{'source':source_manifest()['sha256'],'protocol':digest(protocol()),'model':asdict(c.model_config()),
                       'train':{'seed':19,'variant':c.variant},'workflow':identity(tmp_path)}}
    validate_checkpoint_identity(tmp_path,value,c,19)
    with pytest.raises(RuntimeError,match='Checkpoint'):validate_checkpoint_identity(tmp_path,value,c,1001)
    with pytest.raises(RuntimeError,match='Checkpoint'):validate_checkpoint_identity(tmp_path,value,CONDITIONS[1],19)
